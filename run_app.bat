@echo off
echo Installing required packages...
pip install -r requirements.txt

echo.
echo Creating sample model...
python create_sample_model.py

echo.
echo Starting Streamlit app...
streamlit run app.py

pause
