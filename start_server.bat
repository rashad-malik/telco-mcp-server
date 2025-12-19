@echo off
:: 1. Activate the Conda Environment
:: This sets up all the DLL paths Pandas needs
call "C:\Users\Rashad\anaconda3\Scripts\activate.bat" mcp-analyst_py311

:: 2. Run the Server
:: We use the python that is NOW active in the environment
python "C:\Users\Rashad\Documents\Data Science\mcp-project\scripts\server.py"