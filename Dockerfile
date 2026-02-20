# Use an official Python runtime as a parent image
FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app

# Install the necessary libraries specified in the project description
# pandas: for data manipulation 
# statsmodels: for statistical power analysis 
# scipy: for hypothesis testing 
# matplotlib & seaborn: for generating plots 
RUN pip install --no-cache-dir pandas scipy statsmodels matplotlib seaborn

# Copy the current directory contents into the container at /app
COPY . /app

# Define the default command to run the analysis
CMD ["python", "src/analysis.py"]