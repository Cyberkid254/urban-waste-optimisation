"""Everything that reads or writes the PostgreSQL/PostGIS database."""

import hashlib
import json
from pathlib import Path

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

SCHEMA = Path(__file__).with_name("schema.sql")
METRICS = ("avg_dist", "max_dist", "coverage_pct", "underserved",
           "underserved_ids", "runtime_s", "proven_best", "at_most_above_best_pct")

SCENARIOS = """
SELECT s.*, m.avg_dist, m.max_dist, m.coverage_pct, m.underserved,
       m.underserved_ids, m.runtime_s, m.proven_best, m.at_most_above_best_pct,
       (SELECT array_agg(c.idx ORDER BY x.rank) FROM solution_site x
        JOIN candidate_site c USING (site_id)
        WHERE x.scenario_id = s.scenario_id) AS sites
FROM scenario s LEFT JOIN metric_result m USING (scenario_id)
WHERE s.area_id = %s """


class Store:
    def __init__(self, url: str, reset_runs: bool = True):
        self.pool = ConnectionPool(url, min_size=1, max_size=6, open=True,
                                   kwargs={"row_factory": dict_row})
        with self.pool.connection() as db:
            db.execute(SCHEMA.read_text())
            if reset_runs:  # nothing can be running when the server starts
                db.execute("UPDATE scenario SET status='failed', error='The server "
                           "was stopped during this run.' WHERE status IN "
                           "('created','running')")
            db.execute("DELETE FROM user_session WHERE expires_at < now()")

    def close(self):
        self.pool.close()

    def _rows(self, sql, args=()):
        with self.pool.connection() as db:
            return db.execute(sql, args).fetchall()

    # Input data

    def add_area(self, name, folder: Path, inst, codes, places, boundary, sources) -> int:
        """Save a dataset, or find it if this exact version is already saved."""
        digest = hashlib.sha256((folder / "embu.npz").read_bytes()).hexdigest()
        found = self._rows("SELECT area_id FROM study_area WHERE data_hash=%s", (digest,))
        if found:
            # Names are not part of the version, so better ones can be added.
            area = found[0]["area_id"]
            with self.pool.connection() as db, db.cursor() as cur:
                cur.executemany("UPDATE candidate_site SET place=%s WHERE area_id=%s "
                                "AND idx=%s AND place<>%s",
                                [(t, area, j, t) for j, t in enumerate(places)])
            return area
        shape = json.dumps(boundary["features"][0]["geometry"])
        point = "ST_SetSRID(ST_MakePoint(%s, %s), 32737)"
        today = set(inst.existing.tolist())
        with self.pool.connection() as db, db.cursor() as cur:
            area = cur.execute(
                "INSERT INTO study_area (name, boundary, data_hash) VALUES (%s, "
                "ST_Transform(ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326), 32737), %s) "
                "RETURNING area_id", (name, shape, digest)).fetchone()["area_id"]
            cur.executemany(
                "INSERT INTO demand_point (area_id, idx, location, population) "
                f"VALUES (%s, %s, {point}, %s)",
                [(area, i, float(x), float(y), float(w)) for i, ((x, y), w)
                 in enumerate(zip(inst.demand_xy, inst.weights))])
            cur.executemany(
                "INSERT INTO candidate_site (area_id, idx, code, location, "
                f"is_existing, source, place) VALUES (%s, %s, %s, {point}, %s, %s, %s)",
                [(area, j, codes[j], float(x), float(y), j in today,
                  sources[j in today], places[j]) for j, (x, y) in enumerate(inst.site_xy)])
        return area

    def demand(self, area) -> list[dict]:
        return self._rows(
            "SELECT ST_Y(g) AS lat, ST_X(g) AS lon, population FROM (SELECT idx, "
            "population, ST_Transform(location, 4326) AS g FROM demand_point "
            "WHERE area_id=%s) t ORDER BY idx", (area,))

    def sites(self, area) -> list[dict]:
        return self._rows(
            "SELECT code AS site_id, ST_Y(g) AS lat, ST_X(g) AS lon, is_existing, "
            "place FROM (SELECT idx, code, is_existing, place, ST_Transform(location, 4326) AS g "
            "FROM candidate_site WHERE area_id=%s) t ORDER BY idx", (area,))

    # Scenarios

    @staticmethod
    def _scenario(row) -> dict:
        return {
            "id": row["scenario_id"], "status": row["status"], "error": row["error"],
            "created_at": row["created_at"].isoformat(),
            "settings": {k: row[k] for k in ("p", "threshold_m", "method", "objective",
                                             "distance_model", "seed")},
            "result": {"sites": row["sites"]} | {k: row[k] for k in METRICS}
            if row["status"] == "completed" else None}

    def add_scenario(self, area, s: dict) -> int:
        return self._rows(
            "INSERT INTO scenario (area_id, p, threshold_m, method, objective, "
            "distance_model, seed) VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "RETURNING scenario_id",
            (area, s["p"], s["threshold_m"], s["method"], s["objective"],
             s["distance_model"], s["seed"]))[0]["scenario_id"]

    def set_running(self, scenario_id):
        with self.pool.connection() as db:
            db.execute("UPDATE scenario SET status='running' WHERE scenario_id=%s",
                       (scenario_id,))

    def set_failed(self, scenario_id, error):
        with self.pool.connection() as db:
            db.execute("UPDATE scenario SET status='failed', error=%s "
                       "WHERE scenario_id=%s", (error, scenario_id))

    def set_completed(self, scenario_id, result: dict):
        """Results and status are saved together, or not at all."""
        with self.pool.connection() as db, db.cursor() as cur:
            done = cur.execute(
                "UPDATE scenario SET status='completed' WHERE scenario_id=%s "
                "RETURNING area_id", (scenario_id,)).fetchone()
            if done is None:
                return  # an administrator deleted it while it was running
            cur.executemany(
                "INSERT INTO solution_site (scenario_id, site_id, rank) "
                "SELECT %s, site_id, %s FROM candidate_site "
                "WHERE area_id=%s AND idx=%s",
                [(scenario_id, rank, done["area_id"], j)
                 for rank, j in enumerate(result["sites"], 1)])
            cur.execute(
                f"INSERT INTO metric_result (scenario_id, {', '.join(METRICS)}) "
                f"VALUES (%s{', %s' * len(METRICS)})",
                (scenario_id, *(result.get(k) for k in METRICS)))

    def scenario(self, area, scenario_id) -> dict | None:
        rows = self._rows(SCENARIOS + "AND s.scenario_id=%s", (area, scenario_id))
        return self._scenario(rows[0]) if rows else None

    def scenarios(self, area, limit=100) -> list[dict]:
        rows = self._rows(SCENARIOS + "ORDER BY s.scenario_id DESC LIMIT %s",
                          (area, limit))
        return [self._scenario(r) for r in rows]

    def waiting(self) -> int:
        return self._rows("SELECT count(*) AS n FROM scenario WHERE status IN "
                          "('created', 'running')")[0]["n"]

    def delete_scenario(self, area, scenario_id) -> bool:
        return bool(self._rows("DELETE FROM scenario WHERE area_id=%s AND "
                               "scenario_id=%s RETURNING 1", (area, scenario_id)))

    # Administrators

    def set_user(self, username, password_hash):
        """Add an administrator or change the password, ending old logins."""
        with self.pool.connection() as db:
            user = db.execute(
                "INSERT INTO app_user (username, password_hash) VALUES (%s, %s) "
                "ON CONFLICT (username) DO UPDATE SET password_hash="
                "EXCLUDED.password_hash RETURNING user_id",
                (username, password_hash)).fetchone()["user_id"]
            db.execute("DELETE FROM user_session WHERE user_id=%s", (user,))

    def user(self, username) -> dict | None:
        rows = self._rows("SELECT * FROM app_user WHERE username=%s", (username,))
        return rows[0] if rows else None

    def add_session(self, token_hash, user_id, hours):
        with self.pool.connection() as db:
            db.execute("INSERT INTO user_session VALUES (%s, %s, "
                       "now() + make_interval(hours => %s))",
                       (token_hash, user_id, hours))

    def session_user(self, token_hash) -> str | None:
        rows = self._rows("SELECT username FROM user_session JOIN app_user "
                          "USING (user_id) WHERE token_hash=%s AND expires_at > now()",
                          (token_hash,))
        return rows[0]["username"] if rows else None

    def end_session(self, token_hash):
        with self.pool.connection() as db:
            db.execute("DELETE FROM user_session WHERE token_hash=%s", (token_hash,))
