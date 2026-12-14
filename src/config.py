from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw"
INCOMING_DIR = DATA_DIR / "incoming"
DB_PATH = DATA_DIR / "antibot_system.db"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

EVENTS_PATH = RAW_DATA_PATH / "events.csv"
TRAIN_PATH = RAW_DATA_PATH / "train.csv"
TEST_PATH = RAW_DATA_PATH / "test.csv"

NUM_BATCHES = 4
RANDOM_STATE = 42
OOT_TRAIN_FRAC = 0.65
OOT_VAL_FRAC = 0.15
MIN_RECALL = 0.70

MIN_BATCH_SESSIONS = 100
MAX_DUPLICATE_SHARE = 0.05

SCREEN_MAX_X = 1920
SCREEN_MAX_Y = 1080
PTR_RIGHT_ZONE_X = 1300

SUSPICIOUS_UA_REGEX = (
    r"python-requests|python-urllib3|urllib|node-fetch|go-http-client|"
    r"curl|wget|scrapy|headless|selenium|playwright|puppeteer|bot|spider|crawler"
)

SCRAPING_EVENTS = ("item_view", "search_results_view", "seller_page_view")
ENGAGEMENT_EVENTS = ("photo_swipe", "favorite_add", "login")
CONTACT_EVENTS = ("contact_chat_open", "contact_phone_show", "contact_message_sent")
