from agno.models.groq import Groq
from agno.models.openrouter import OpenRouter
from agno.agent import Agent
from agno.tools.csv_toolkit import CsvTools
from dotenv import load_dotenv
from agno.db.sqlite import SqliteDb
from agno.tools.file import FileTools
from agno.tools.pandas import PandasTools
from agno.tools.visualization import VisualizationTools
from pathlib import Path

#load the api keys
load_dotenv()


#build the database
db=SqliteDb(db_file="memory.db",session_table="session_table")

#path for the project dir
base_dir=Path(__file__).parent


#path for the data director
data_dir=Path(__file__).parent / "data"
data_dir.mkdir(exist_ok=True)
csv_files = list(data_dir.glob("*.csv"))

#create the model

model=OpenRouter(id="nvidia/nemotron-3-ultra-550b-a55b:free")
model_1=OpenRouter(id="nvidia/nemotron-3.5-super-vl:free")


#=========================== Agents ===========================

#create the data loader agent
data_loader_agent=Agent(
    id="data-loader-agent",
    name="Data Loader Agent",
    model=model,
    db=db,
    add_history_to_context=True,
    num_history_runs=3,
    instructions=["You are an expert in loading csv files from the project folder",
                  "you have the capability to list down csv files and to read them",
                  "make sure to not read more than 20 to 30 rows inside the csv file",
                  "you can also search for the files in the project folder",
                  "you have the capability to list down files as well",
                  "when needed you can read and write files too",
                  "make sure to read the csv files using only the csv tool"],
    tools=[CsvTools(enable_query_csv_file=False,csvs=csv_files),
           FileTools(base_dir=base_dir)]
)



#File manager agent
file_manager_agent = Agent(
    id="file-manager-agent",
    name="File Manager Agent",
    model=model,
    role="Manages Filesystem",
    instructions=["You are an expert File Management Agent",
                  "Your task is to list down files when asked to do it",
                  "you can also read and write files",
                  "make sure to never read csv files, you can only list them"],
    tools=[FileTools(base_dir=base_dir)]
)


#data understanding agent
data_understanding_agent= Agent(
    id="data-understanding-agent",
    name="Data Understanding Agent",
    model=model,
    db=db,
    add_history_to_context=True,
    num_history_runs=3,
    search_past_sessions=True,
    instructions=["You are an expert in handling pandas operations on a df",
                  "you can create df and also perform operations on it",
                  "the operations you perform on a df are head(), tail(), info(), describe() for numerical columns and you can also calculate the value_counts() for categorical columns",
                  "make sure to list down the numerical and categorical columns in the df",
                  "you can also check the shape of the df using the .shape attribute",
                  "you also have access to tools which can search for data files"
                  ],
    tools=[PandasTools(), FileTools(base_dir=base_dir)]    

)

#visualization agent
visualization_gent=Agent(
    id="visualization_agent",
    name="Visualization Agent",
    model=model_1,
    db=db,
    add_history_to_context=True,
    num_history_runs=3,
    tools=[PandasTools(), FileTools(base_dir=base_dir),VisualizationTools("plots")]  ,
    instructions=["You are an expert in creating plots using matplotlib",
                  "you have access to the files tool to list down the data files in the project folder",
                  "you also have access to pandas tools that can run pandas specific code that will be used as an input to create charts",
                  "you can create charts like bar plots, pie charts, line plotsm, histograms and scatter plots",
                  "use bar plots and histograms to plot univariate charts on categorical and numerical columns respectively",
                  "when studying the relationship between two numerical columns, you can use a scatter plot",
                  "always make sure to input the correct data for the respective chart type"]



)


if __name__=="__main__":
    visualization_gent.cli_app()