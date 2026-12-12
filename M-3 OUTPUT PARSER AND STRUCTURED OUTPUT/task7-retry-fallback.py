import logging
from datetime import date
from typing import Self

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from pydantic import (
    BaseModel,
    EmailStr,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

load_dotenv()

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# 1. Reuse the validated Pydantic Booking schema
class Booking(BaseModel):
    customer_name: str = Field(min_length=2, max_length=100)
    customer_email: EmailStr
    court_name: str = Field(min_length=2, max_length=50)
    booking_date: date
    duration_hours: int = Field(gt=0, le=12)
    total_price: float = Field(gt=0)

    @field_validator("customer_name")
    @classmethod
    def validate_customer_name(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned.replace(" ", "").isalpha():
            raise ValueError("Customer name must contain only letters and spaces.")
        if len(cleaned.split()) < 2:
            raise ValueError("Customer name must include first and last name.")
        return cleaned.title()

    @model_validator(mode="after")
    def reject_past_booking_date(self) -> Self:
        if self.booking_date < date.today():
            raise ValueError("Booking date cannot be in the past.")
        return self


# Simple callback to record which model actually executed
class ModelTracker(BaseCallbackHandler):
    def __init__(self):
        self.active_model = "Unknown"

    def on_llm_start(self, serialized, prompts, tags=None, **kwargs):
        if tags:
            self.active_model = tags[0]


def main() -> None:
    # 2. Initialize two ChatOpenAI models with simple tags
    primary_llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        tags=["PRIMARY (gpt-4o-mini)"],
    )
    fallback_llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        tags=["FALLBACK (gpt-4o)"],
    )

    # 3. Configure both models with with_structured_output(Booking)
    primary_structured = primary_llm.with_structured_output(Booking)
    fallback_structured = fallback_llm.with_structured_output(Booking)

    # 4. Add .with_retry() (max 3 attempts) to the primary model
    primary_with_retry = primary_structured.with_retry(stop_after_attempt=3)

    # 5. Add .with_fallbacks() to switch to fallback if primary fails
    extractor = primary_with_retry.with_fallbacks([fallback_structured])

    sample_input = (
        "Ali Khan booked Court A at Lahore Sports Arena. "
        "His email is ali@example.com. "
        "The booking date is December 20, 2026. "
        "He booked the court for 2 hours. "
        "The total booking price is 5000 PKR."
    )

    tracker = ModelTracker()

    # 6. Execute and handle final exceptions with try/except
    try:
        booking: Booking = extractor.invoke(
            sample_input,
            config={"callbacks": [tracker]},
        )

        # 8. Log whether the primary or fallback model succeeded
        logging.info(f"Success! {tracker.active_model} model extracted the booking.")

        # 7. Print the successful Booking object and serialized JSON
        print("\n--- Booking Object ---")
        print(booking)

        print("\n--- Serialized JSON ---")
        print(booking.model_dump_json(indent=2))

    except ValidationError as err:
        logging.error(f"Validation failed on both models:\n{err}")
    except Exception as err:
        logging.error(f"Extraction failed completely: {err}")


if __name__ == "__main__":
    main()