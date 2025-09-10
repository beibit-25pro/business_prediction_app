Write-Host "Installing required packages..." -ForegroundColor Blue
pip install -r requirements.txt

Write-Host "`nCreating sample model..." -ForegroundColor Blue
python create_sample_model.py

Write-Host "`nStarting Streamlit app..." -ForegroundColor Blue
streamlit run app.py

Read-Host "Press Enter to exit"
