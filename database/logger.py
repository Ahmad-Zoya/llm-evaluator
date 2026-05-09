import sqlite3
import json
import os
from datetime import datetime

DB_PATH = "evaluator.db"


class EvaluationLogger:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS evaluations (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp       TEXT,
                prompt          TEXT,
                query_type      TEXT,
                model           TEXT,
                accuracy        REAL,
                completeness    REAL,
                conciseness     REAL,
                reasoning       REAL,
                overall         REAL,
                verdict         TEXT,
                latency_ms      REAL,
                winner          INTEGER
            )
        """)
        conn.commit()
        conn.close()

    def log_evaluation(self, prompt, query_type, scores):
        """Log all model scores for one prompt."""
        if not scores:
            return
        winner = scores[0]["model"]  # first = highest score
        conn   = sqlite3.connect(self.db_path)
        for s in scores:
            conn.execute("""
                INSERT INTO evaluations
                (timestamp, prompt, query_type, model,
                 accuracy, completeness, conciseness,
                 reasoning, overall, verdict, latency_ms, winner)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                datetime.now().isoformat(),
                prompt[:300],
                query_type,
                s["model"],
                s.get("accuracy",     0),
                s.get("completeness", 0),
                s.get("conciseness",  0),
                s.get("reasoning",    0),
                s.get("overall",      0),
                s.get("verdict",      ""),
                s.get("latency_ms",   0),
                1 if s["model"] == winner else 0
            ))
        conn.commit()
        conn.close()

    def get_routing_table(self):
        """
        Returns win rate per model per query type.
        This is the routing table that improves over time.
        """
        conn = sqlite3.connect(self.db_path)
        c    = conn.cursor()
        c.execute("""
            SELECT
                query_type,
                model,
                COUNT(*)                        as total,
                SUM(winner)                     as wins,
                AVG(overall)                    as avg_score,
                AVG(latency_ms)                 as avg_latency
            FROM evaluations
            GROUP BY query_type, model
            ORDER BY query_type, wins DESC
        """)
        rows = c.fetchall()
        conn.close()

        table = {}
        for row in rows:
            qt = row[0]
            if qt not in table:
                table[qt] = []
            table[qt].append({
                "model":       row[1],
                "total":       row[2],
                "wins":        row[3],
                "win_rate":    round(row[3] / row[2] * 100, 1)
                               if row[2] > 0 else 0,
                "avg_score":   round(row[4], 2),
                "avg_latency": round(row[5], 2)
            })
        return table

    def get_history(self, limit=50):
        conn = sqlite3.connect(self.db_path)
        c    = conn.cursor()
        c.execute("""
            SELECT timestamp, prompt, query_type,
                   model, overall, verdict, latency_ms, winner
            FROM evaluations
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))
        rows = c.fetchall()
        conn.close()
        return [
            {
                "timestamp":  r[0],
                "prompt":     r[1],
                "query_type": r[2],
                "model":      r[3],
                "overall":    r[4],
                "verdict":    r[5],
                "latency_ms": r[6],
                "winner":     bool(r[7])
            }
            for r in rows
        ]

    def get_stats(self):
        conn = sqlite3.connect(self.db_path)
        c    = conn.cursor()
        c.execute("""
            SELECT
                COUNT(DISTINCT timestamp || prompt) as total_evals,
                COUNT(DISTINCT model)               as total_models,
                AVG(overall)                        as avg_score,
                COUNT(DISTINCT query_type)          as query_types
            FROM evaluations
        """)
        row = c.fetchone()
        conn.close()
        return {
            "total_evaluations": row[0] or 0,
            "models_tracked":    row[1] or 0,
            "avg_score":         round(row[2] or 0, 2),
            "query_types":       row[3] or 0
        }