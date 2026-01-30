import os
from sys import argv
from dotenv import load_dotenv
from google import genai
from functions.get_files_info import schema_get_files_info
from functions.get_file_content import schema_get_file_content
from functions.write_file import schema_write_file
from functions.run_python_file import schema_run_python_file
from call_function import call_function

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

def main():
    if (len(argv) < 2):
        print("Prompt is required to run this scrypt")
        exit(1)

    prompt = argv[1]
    types = genai.types
    model_name = "gemini-2.0-flash-001"
    system_prompt = """
You are a helpful AI coding agent.

When a user asks a question or makes a request, make a function call plan. You can perform the following operations:

- List files and directories
- Read file contents
- Execute Python files with optional arguments
- Write or overwrite files

All paths you provide should be relative to the working directory. You do not need to specify the working directory in your function calls as it is automatically injected for security reasons.
"""
    available_functions = types.Tool(
        function_declarations=[
            schema_get_files_info,
            schema_get_file_content,
            schema_write_file,
            schema_run_python_file,
        ]
    )
    config=types.GenerateContentConfig(
        tools=[available_functions], system_instruction=system_prompt
    )
    messages = [
        types.Content(role="user", parts=[types.Part(text=prompt)]),
    ]

    tries = -1
    while(tries < 5):
        tries += 1

        try:
            response = client.models.generate_content(
                model=model_name, contents=messages, config=config,
            )

            for candidate in response.candidates:
                messages.append(candidate.content)

            if(response.function_calls):
                for part in response.function_calls:
                    verbose = False
                    if (len(argv) == 3 and argv[2] == "--verbose"):
                        verbose = True
                    part.args["working_directory"] = "./calculator"
                    result = call_function(types.FunctionCall(name=part.name, args=part.args), verbose)

                    try:
                        results = list(result.parts[0])
                    except:
                        print(f"The function call result isn't correct")

                    if(verbose):
                        print(f"-> {result.parts[0].function_response.response}")
                for res in results:
                    messages.append([
                        types.Content(role="user", parts=[types.Part(text=res)])
                    ])
            elif(response.text):
                print(response.text)
                break
        except Exception as e:
            print(f"Got an error during agent loop {e}")
            break

if __name__ == "__main__":
    main()

