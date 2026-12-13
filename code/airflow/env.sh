export AIRFLOW_HOME=$HOME/dsan6000-final/finish/airflow
export AIRFLOW__CORE__DAGS_FOLDER=$AIRFLOW_HOME/dags
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__WEBSERVER__WEB_SERVER_HOST=127.0.0.1
export AIRFLOW__WEBSERVER__WEB_SERVER_PORT=8080
export no_proxy='*'   # macOS: avoids the fork-safety crash in task subprocesses
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
