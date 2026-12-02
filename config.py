"""Central settings. Change values here, not inside the modules."""
DAY = 86400
ENTITIES = ["card1", "addr1", "P_emaildomain", "DeviceInfo"]   # proxy graph nodes
NOT_FEATURES = {"card1", "addr1", "DeviceInfo"}                # high-cardinality ids: graph only
ID_COLS = {"TransactionID", "isFraud", "TransactionDT", "day"}
DELAYS = (0, 3, 7, 14)          # label delay in days
SEEDS = (0, 1, 2)
CUTOFF_FRAC = 0.67              # first 67% of time = initial training window
RETRAIN_DAYS = 7                # weekly retraining in the rolling evaluation
WINDOWS = {"1h": 3600, "1d": DAY, "7d": 7 * DAY}   # graph-feature windows
K_NEIGHBOURS = 8                # past neighbours per entity for the GNN
NEIGHBOUR_MAX_AGE = 7 * DAY
PSI_THRESHOLD = 0.25            # >0.25 = drift (rule of thumb; tune on validation)
ALERT_RATE = 0.01               # investigators can check the top 1% of scores
