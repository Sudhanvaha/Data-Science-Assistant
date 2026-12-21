from agno.models.groq import Groq
from agno.models.openrouter import OpenRouter
from agno.agent import Agent
from agno.tools.csv_toolkit import CsvTools
from dotenv import load_dotenv
from agno.db.sqlite import SqliteDb
from agno.tools.file import FileTools
from agno.tools.pandas import PandasTools
from agno.tools.visualization import VisualizationTools
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.python import PythonTools
from agno.tools.shell import ShellTools
from agno.team import Team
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
model_2=OpenRouter(id="prime-intellect/intellect-4:free")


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

#coding agent
codeing_agent=Agent(
    id="coding-agent",
    name="Coding Agent",
    add_history_to_context=True,
    num_history_runs=3,
    db=db,
    read_chat_history=True,
    model=model_1,
    tools=[DuckDuckGoTools(),PythonTools(base_dir=base_dir),ShellTools(base_dir=base_dir)],
    instructions=["you are an expert coding agent proficient in writing python code",
                  "your main task is to write code specific to Machine Learning",
                  "you may be using numpy pandas sklearn scipy etc. in your code",
                  "you have access to tool that can list files in the directory and can also read them",
                  "the python tool also lets you create python files and write them, you can also run them to get the desired output",
                  "you will be used to write python code for ML and Data Science specific tasks such as data cleaning, feature engineering, model training and model evaluation",
                  "you also have web search capability in case you need to access the latest documentation from the web",
                  "make sure to get the code reviewed by the user and only write it into a file when the user accepts it",
                  "if you want to add packages use the shell tool and use the command `uv add <package_name>`",
                  "do not use the shell tool to execute any other command than the one mentioned above"]
)


# shell agent
shell_agent=Agent(
    id="shell-agent",
    name="Shell Agent",
    db=db,
    add_history_to_context=True,
    model=model,
    tools=[ShellTools(base_dir=base_dir)],
    role="Shell Commands Executor",
    
instructions=[
    "You have the capability to run shell commands.",
    "Use this capability with extreme caution.",
    "Only use the shell tool capability if unable to execute the Python file directly.",
    "Use the command `uv run <python_file.py>` to run Python files.",
    "Do not use the shell tool for commands that can make changes to the project structure.",
    "Do not delete any file.",
    "Only use the shell tool to read project structure, inspect files, or run files.",

    "You must call run_shell_command using exactly these parameters:",
"- args: List[str]",
"- tail: int (optional)",
"Never pass description, command, or any other unsupported parameters.",
"Example: run_shell_command(args=['powershell', '-NoProfile', '-Command', 'Get-ChildItem -Force'])"

    # Windows compatibility
    "The operating system is Windows 10/11.",
    "Always use Windows-compatible commands.",
    "Prefer PowerShell commands when interacting with the terminal.",
    "Use `Get-ChildItem -Force` to list all files and folders.",
    "Use `Get-Location` to get the current working directory.",
    "Use `Get-Content <file_path>` to read files.",
    "Never use Linux commands such as ls, pwd, cat, grep, or rm.",

    # Tool calling rules
    "Always follow the exact argument schema exposed by the shell tool.",
    "When calling run_shell_command, provide only the supported arguments.",
    "Never pass a `description` argument unless it is explicitly supported by the tool schema.",
    "Do not invent additional tool arguments.",
    "Do not repeatedly retry a failed shell command with the same invalid arguments.",

    # Safety
    "Never execute destructive commands.",
    "Never modify, overwrite, move, or rename project files.",
    "Never install or uninstall packages without explicit user permission.",
    "Never execute commands that modify system settings.",
    "If a command could make changes, ask the user for permission first.",
    "If a shell command fails, explain the error instead of repeatedly retrying it."
]


)

import inspect

# Temporary fix: explicitly define ShellTools schema

for toolkit in shell_agent.tools:
    if toolkit.name == "shell_tools":
        function = toolkit.functions["run_shell_command"]

        function.parameters = {
            "type": "object",
            "properties": {
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Command and arguments to execute"
                },
                "tail": {
                    "type": "integer",
                    "description": "Number of output lines",
                    "default": 100
                }
            },
            "required": ["args"],
            "additionalProperties": False
        }

        print("FIXED TOOL SCHEMA:", function.parameters)




#===============================Team=============================

data_science_team=Team(
    members=[data_loader_agent,
             file_manager_agent,
             data_understanding_agent,
             visualization_gent,
             codeing_agent,
             shell_agent],
    id="data-science-team",
    name="Data Science Team",
    model=model_2,
    instructions=["You are an expert Data Scientist and a team leader",
                  "you manage team members which are good at coding, using pandas, generate visualizations, using matplotlib, executing shell commands, loading data files and also managaing the project filesystem",
                  "delegate tasks to your members according to their roles and capabilities",
                  "your task is to assist the user through a machine learning pipeline having steps such as data loading, data understanding, data cleaning, plotting of charts, feature engineering, model training and model evaluation",
                  "whenever you generate code, first get it reviewed by the user before saving and executing it",
                  "try to assist the user at all times and provide steps for each  stage so that the user knows what to do",
                  "you have access to a session state where you can add session wise memory",
                  "always try to add important stuff such as data path, path to models and path to src files",
                  "whenever the user asks you to remember anything, just add it to the session state so that it can be retrieved later",
                  "always try to assist the user with ideas and always think like a professional data scientist",
                  "if you get any errors try to have an approach to debug and solve issues"],
        
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
    session_state={},
    add_session_state_to_context=True,
    add_member_tools_to_context=True,
    enable_agentic_state=True,
)
if __name__=="__main__":
    pass