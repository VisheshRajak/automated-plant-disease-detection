# Streamlit Community Cloud Deployment

The application is ready for deployment from a GitHub repository. Include app.py, common.py, requirements.txt, models/efficientnet.pt and assets/sample.jpg. The remaining project files can also be included for reproducibility. The dataset archive and virtual environment are unnecessary.

1. Put the project files in a repository you administer.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub account that owns or administers the repository.
3. Choose Create app, select the repository and branch, and set the entrypoint to app.py if the project is at the repository root. For a nested project folder, use its relative path.
4. Deploy and open the assigned streamlit.app URL. Select Try a sample leaf and Analyze leaf to verify inference.

The deployment uses CPU PyTorch wheels. The included checkpoint is a demonstration trained on a subset of the supplied data. Cloud resource availability can affect startup time.

See the [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) for current instructions.
