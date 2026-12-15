from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw"
INCOMING_DIR = DATA_DIR / "incoming"
DB_PATH = DATA_DIR / "antibot_system.db"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EVALUATION_DIR = REPORTS_DIR / "evaluation"
EVALUATION_FIGURES_DIR = EVALUATION_DIR / "figures"

EVENTS_PATH = RAW_DATA_PATH / "events.csv"
TRAIN_PATH = RAW_DATA_PATH / "train.csv"
TEST_PATH = RAW_DATA_PATH / "test.csv"

NUM_BATCHES = 4
RANDOM_STATE = 42
OOT_TRAIN_FRAC = 0.65
OOT_VAL_FRAC = 0.15

# Критерии приёмки модели на отложенной выборке
MIN_PR_AUC = 0.65
MIN_PRECISION = 0.55
MIN_RECALL = 0.70
MIN_PR_AUC_GAIN = 0.10  # Прирост PR-AUC относительно DummyBaseline

# Стоимость ошибок в условных единицах
COST_FP = 2  # Человека приняли за бота
COST_FN = 1  # Бота приняли за человека

# Бутстреп для оценки качества
N_BOOTSTRAP = 1000
CONFIDENCE_LEVEL = 0.95

# Мониторинг новых порций
PSI_WARNING = 0.10
PSI_CRITICAL = 0.25
PSI_FEATURES = (
    "dt_q75", "dt_median", "contact_share", "ptr_x_std", "items_per_category",
)
MAX_PREDICTED_BOT_SHARE = 0.12
MAX_ANOMALY_SHARE = 0.20
MAX_MISSING_PLATFORM_SHARE = 0.05

# Мониторинг после получения разметки
MAX_PR_AUC_DROP = 0.05
MAX_BOT_SHARE_GAP = 0.05  # Разница между прогнозной и фактической долей ботов

# Проверки качества данных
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
