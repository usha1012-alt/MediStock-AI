# PHARMANEX  AI — Streamlit Web Application

A beginner-friendly educational prototype for medicine inventory and supply intelligence.

## Included modules
1. Inventory Management
2. Stockout Prediction
3. Expiry Intelligence
4. Smart Redistribution
5. Smart Procurement

## Run on your computer

1. Install Python 3.10 or newer from https://www.python.org/downloads/ (on Windows, select **Add Python to PATH**).
2. Extract this ZIP into a folder.
3. Open a terminal in the extracted folder. On Windows, open the folder in File Explorer, click the address bar, type `cmd`, and press Enter.
4. Install packages:
   `python -m pip install -r requirements.txt`
5. Start the website:
   `python -m streamlit run app.py`
6. Open the Local URL shown in the terminal, usually http://localhost:8501.

## Deploy online with Streamlit Community Cloud

1. Create/sign in to GitHub: https://github.com/
2. Create a repository such as `medistock-ai`.
3. Upload `app.py`, `requirements.txt`, and the `data` folder (including `inventory.csv`).
4. Open https://share.streamlit.io/ and sign in with GitHub.
5. Choose **Create app**.
6. Select your repository, branch (usually `main`), and main file path `app.py`.
7. Select **Deploy**. Streamlit installs packages from `requirements.txt`.
8. Once deployment finishes, Streamlit provides a public website link.

## Important data note
This starter version saves changes in a CSV file. It is suitable for a prototype and demonstration, not for multiple users or production healthcare operations. Hosted app files can be reset during redeployment or environment restart. For a real multi-user system, use a managed database and add authentication, audit logs, backups and access controls.

## Data columns
Facility, Medicine, Stock, Daily_Consumption, Days_To_Expiry, Reorder_Level, Lead_Time_Days, Distance_KM.

The included inventory is simulated. Do not enter patient information or rely on this prototype for clinical or purchasing decisions.
