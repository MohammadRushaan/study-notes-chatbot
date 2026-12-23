
# client = SoftwareClient("hfhdsf,hdjdsf") # Wrong way the api key is hardcoded

""" You dont load the api key from a file 
    instead you use environment variables 
    or system variables"""

""" Goto cmd , setx TESTING_PRACTICE_API_KEY "dfdkfjsdhfd" """

import os

api_key = os.getenv("TESTING_PRACTICE_API_KEY")
print(api_key)

""" The Other way involves using a .env file
    example , put TEST2_API= "fhdfhdfh" in env
    after that we load the variables from .env file
    we will need to download python-dotenv library
"""
# from dotenv import load_dotenv

# load_dotenv(override = True) To override system env variables and 
#                              load from the env file, system will load from env file


""" Another way is to use config files"""