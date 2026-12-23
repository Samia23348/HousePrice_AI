
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Quartiers autorisés selon le dataset d'entraînement
VALID_NEIGHBORHOODS = {
    "Ain Sebaa",
    "Centre",
    "Maarif",
    "Sidi Maarouf",
}


class HouseFeatures(BaseModel):

    model_config = ConfigDict(extra="forbid")

    area_m2: float | None = Field(default=None, gt=0)

    bedrooms: int | None = Field(default=None, ge=0, le=20)

    bathrooms: int | None = Field(default=None, ge=0, le=20)

    age_years: float | None = Field(default=None, ge=0, le=200)

    distance_center_km: float | None = Field(default=None, ge=0)

    neighborhood: str | None = None

    @field_validator("neighborhood")
    @classmethod
    def validate_neighborhood(cls, value):
        if value is not None and value not in VALID_NEIGHBORHOODS:
            raise ValueError(
                f"Quartier inconnu : {value}. "
                f"Quartiers autorisés : {sorted(VALID_NEIGHBORHOODS)}"
            )
        return value
