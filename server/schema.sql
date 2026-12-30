CREATE EXTENSION IF NOT EXISTS postgis;

-- One row per version of the input data. Uploading a survey adds a version, so
-- old runs keep pointing at the places they were made with.
CREATE TABLE IF NOT EXISTS study_area (
    area_id     integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        text NOT NULL,
    boundary    geometry(Geometry, 32737) NOT NULL,
    data_hash   text NOT NULL UNIQUE,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- idx is the position in the cached distance matrix.
CREATE TABLE IF NOT EXISTS demand_point (
    demand_id   integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    area_id     integer NOT NULL REFERENCES study_area ON DELETE CASCADE,
    idx         integer NOT NULL,
    location    geometry(Point, 32737) NOT NULL,
    population  double precision NOT NULL CHECK (population >= 0),
    UNIQUE (area_id, idx)
);
CREATE INDEX IF NOT EXISTS demand_point_location ON demand_point USING gist (location);

CREATE TABLE IF NOT EXISTS candidate_site (
    site_id     integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    area_id     integer NOT NULL REFERENCES study_area ON DELETE CASCADE,
    idx         integer NOT NULL,
    code        text NOT NULL,
    location    geometry(Point, 32737) NOT NULL,
    is_existing boolean NOT NULL,
    source      text NOT NULL CHECK (source IN ('survey', 'placeholder')),
    UNIQUE (area_id, idx),
    UNIQUE (area_id, code)
);
-- A description of where the site is. Added after the first version.
ALTER TABLE candidate_site ADD COLUMN IF NOT EXISTS place text NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS candidate_site_location ON candidate_site USING gist (location);

CREATE TABLE IF NOT EXISTS scenario (
    scenario_id    integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    area_id        integer NOT NULL REFERENCES study_area ON DELETE CASCADE,
    p              integer NOT NULL CHECK (p > 0),
    threshold_m    double precision NOT NULL,
    method         text NOT NULL,
    objective      text NOT NULL,
    distance_model text NOT NULL,
    seed           integer NOT NULL,
    status         text NOT NULL DEFAULT 'created'
                   CHECK (status IN ('created', 'running', 'completed', 'failed')),
    error          text,
    created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS solution_site (
    scenario_id integer NOT NULL REFERENCES scenario ON DELETE CASCADE,
    site_id     integer NOT NULL REFERENCES candidate_site ON DELETE CASCADE,
    rank        integer NOT NULL,
    PRIMARY KEY (scenario_id, site_id)
);

CREATE TABLE IF NOT EXISTS metric_result (
    metric_id    integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    scenario_id  integer NOT NULL UNIQUE REFERENCES scenario ON DELETE CASCADE,
    avg_dist     double precision NOT NULL,
    max_dist     double precision NOT NULL,
    coverage_pct double precision NOT NULL,
    underserved  integer NOT NULL,
    underserved_ids integer[] NOT NULL,
    runtime_s    double precision NOT NULL,
    proven_best  boolean,
    at_most_above_best_pct double precision
);

CREATE TABLE IF NOT EXISTS app_user (
    user_id       integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    username      text NOT NULL UNIQUE,
    password_hash text NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS user_session (
    token_hash text PRIMARY KEY,
    user_id    integer NOT NULL REFERENCES app_user ON DELETE CASCADE,
    expires_at timestamptz NOT NULL
);
