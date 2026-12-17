from agno.models.groq import Groq
from agno.models.openrouter import OpenRouter
from agno.agent import Agent
from agno.tools.csv_toolkit import CsvTools
from dotenv import load_dotenv
from agno.db.sqlite import SqliteDb
from agno.tools.file import FileTools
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
model_1=Groq(id="openai/gpt-oss-120b")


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


if __name__=="__main__":
    data_loader_agent.cli_app()