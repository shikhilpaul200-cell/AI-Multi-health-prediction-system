from datetime import datetime
from pathlib import Path
import sqlite3

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "prediction_history.db"


def get_connection():
    """Return a SQLite database connection."""

    return sqlite3.connect(DATABASE_PATH)


def create_prediction_table():
    """Create the prediction history table."""

    connection = get_connection()

    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_name TEXT NOT NULL,
                disease TEXT NOT NULL,
                prediction TEXT NOT NULL,
                probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        connection.commit()

    finally:
        connection.close()


def save_prediction(
    patient_name: str,
    disease: str,
    prediction: str,
    probability: float,
    risk_level: str
):
    """Save one prediction result."""

    create_prediction_table()

    connection = get_connection()

    try:
        connection.execute(
            """
            INSERT INTO prediction_history (
                patient_name,
                disease,
                prediction,
                probability,
                risk_level,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                patient_name.strip() or "Anonymous",
                disease,
                prediction,
                float(probability),
                risk_level,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
        )

        connection.commit()

    finally:
        connection.close()


def get_prediction_history() -> pd.DataFrame:
    """Return all stored predictions."""

    create_prediction_table()

    connection = get_connection()

    try:
        dataframe = pd.read_sql_query(
            """
            SELECT
                id,
                patient_name,
                disease,
                prediction,
                probability,
                risk_level,
                created_at
            FROM prediction_history
            ORDER BY id DESC
            """,
            connection
        )

        return dataframe

    finally:
        connection.close()


def delete_prediction(record_id: int):
    """Delete one prediction using its ID."""

    connection = get_connection()

    try:
        connection.execute(
            """
            DELETE FROM prediction_history
            WHERE id = ?
            """,
            (int(record_id),)
        )

        connection.commit()

    finally:
        connection.close()


def clear_prediction_history():
    """Delete every prediction record."""

    connection = get_connection()

    try:
        connection.execute(
            "DELETE FROM prediction_history"
        )

        connection.commit()

    finally:
        connection.close()


create_prediction_table()