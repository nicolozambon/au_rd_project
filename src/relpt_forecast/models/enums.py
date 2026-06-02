"""Domain enumerations for the restaurant chain (v2 — 10-table schema)."""

from enum import StrEnum


class Climate(StrEnum):
    TROPICAL = "tropical"
    TEMPERATE = "temperate"
    CONTINENTAL = "continental"
    ARID = "arid"


class RestaurantType(StrEnum):
    FAST_FOOD = "fast_food"
    CASUAL = "casual"
    FINE_DINING = "fine_dining"


class MenuCategory(StrEnum):
    APPETIZER = "appetizer"
    MAIN = "main"
    DESSERT = "dessert"
    DRINK = "drink"
    SIDE = "side"


class MarginTier(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SupplierReliability(StrEnum):
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"


class EmployeeRole(StrEnum):
    MANAGER = "manager"
    CHEF = "chef"
    SERVER = "server"
    BARTENDER = "bartender"


class EmployeeSkill(StrEnum):
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"


class PromotionType(StrEnum):
    DISCOUNT = "discount"
    HAPPY_HOUR = "happy_hour"
    EVENT = "event"
    HOLIDAY = "holiday"


class CampaignChannel(StrEnum):
    SOCIAL_MEDIA = "social_media"
    TV = "tv"
    LOCAL_PRINT = "local_print"
    INFLUENCER = "influencer"
