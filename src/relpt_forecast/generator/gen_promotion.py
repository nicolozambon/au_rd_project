"""Generate Promotion event entities (→ Restaurant, → Campaign)."""

from datetime import date, timedelta

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.enums import PromotionType
from relpt_forecast.models.promotion import Promotion

_PROMO_PROFILES = [
    (PromotionType.DISCOUNT,   (10, 30), (5, 14)),
    (PromotionType.HAPPY_HOUR, (15, 25), (7, 21)),
    (PromotionType.EVENT,      (0, 5),   (1, 3)),
    (PromotionType.HOLIDAY,    (5, 15),  (3, 7)),
]

_HOLIDAY_ANCHORS = [
    (1, 1), (2, 14), (4, 20), (5, 1), (7, 4),
    (10, 31), (11, 25), (12, 20), (12, 25), (12, 31),
]


@register
class PromotionGenerator(EntityGenerator):
    table_name = "promotion"
    depends_on = ("restaurant", "campaign")

    def generate(self, data: GeneratedData) -> None:
        restaurants = data.get_all("restaurant")
        campaigns = data.get_all("campaign")
        start = self.config.temporal.start_date
        end = self.config.temporal.end_date

        for rest in restaurants:
            n_promos = self.rng.randint(5, 15)
            for _ in range(n_promos):
                profile = self.rng.choice(_PROMO_PROFILES)
                ptype, (disc_lo, disc_hi), (dur_lo, dur_hi) = profile

                # Pick campaign (3-hop signal: campaign.reach_multiplier affects promo effectiveness).
                campaign = self.rng.choice(campaigns)

                if ptype == PromotionType.HOLIDAY:
                    anchor = self.rng.choice(_HOLIDAY_ANCHORS)
                    year = self.rng.randint(start.year, end.year)
                    try:
                        base = date(year, anchor[0], anchor[1])
                    except ValueError:
                        base = date(year, anchor[0], 28)
                    promo_start = base - timedelta(days=self.rng.randint(0, 5))
                else:
                    promo_start = self.rng.random_date_in_range(start, end)

                promo_start = max(promo_start, start)
                duration = self.rng.randint(dur_lo, dur_hi)
                promo_end = min(promo_start + timedelta(days=duration), end)

                data.add("promotion", Promotion(
                    pk=self.rng.uuid(),
                    restaurant_pk=rest.pk,
                    campaign_pk=campaign.pk,
                    type=ptype,
                    discount_pct=round(self.rng.uniform(disc_lo, disc_hi), 1),
                    start_date=promo_start,
                    end_date=promo_end,
                ))
