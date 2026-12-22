-- One row per counter key; the window number resets the count, so the table never needs cleaning.
CREATE TABLE counter (k TEXT PRIMARY KEY, win INTEGER NOT NULL, n REAL NOT NULL);
-- Every accepted gift/appeal, keyed by the client's idempotency key so a retry returns the same answer.
CREATE TABLE ledger (idem TEXT PRIMARY KEY, kind TEXT NOT NULL, actor TEXT NOT NULL, t INTEGER NOT NULL, resp TEXT NOT NULL);
