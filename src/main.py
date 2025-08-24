from src.eda import run_eda
from src.etl import run_etl


def main():
    '''
    Calls the etl.py and eda.py files to execute the workflow.
    Displays an error message in case the workflow is interrupted.
    '''
    try:
        print("Running ETL process...")
        run_etl()
        print("ETL process completed successfully.")

        print("\nRunning EDA process...")
        run_eda()
        print("EDA process completed successfully.")

        print("\n🎉 Workflow finished successfully!")

    except Exception as e:
        print(f"An error occurred during the workflow: {e}")


if __name__ == "__main__":
    main()