from datetime import date
from typing import Self

from dotenv import load_dotenv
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


# 1 & 2. Define the Pydantic Booking model with all required fields
class Booking(BaseModel):
    customer_name: str = Field(
        min_length=2,
        max_length=100,
        description="Full name of the customer",
    )
    customer_email: EmailStr = Field(
        description="Valid email address of the customer",
    )
    court_name: str = Field(
        min_length=2,
        max_length=50,
        description="Name of the booked court only (e.g., 'Court A')",
    )
    booking_date: date = Field(
        description="Booking date in YYYY-MM-DD format",
    )
    duration_hours: int = Field(
        gt=0,
        le=12,
        description="Duration in hours (must be greater than 0 and at most 12)",
    )
    total_price: float = Field(
        gt=0,
        description="Total booking price as a numeric value (must be > 0)",
    )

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
            raise ValueError(
                f"Booking date ({self.booking_date}) cannot be in the past."
            )
        return self


def main() -> None:
    # 3. Initialize ChatOpenAI and bind with_structured_output(Booking)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(Booking)

    # 4. Extract booking data from unstructured text
    sample_input = (
        "Ali Khan booked Court A at Lahore Sports Arena. "
        "His email is ali@example.com. "
        "The booking date is December 20, 2026. "
        "He booked the court for 2 hours. "
        "The total booking price is 5000 PKR."
    )
    original_booking: Booking = structured_llm.invoke(sample_input)

    # 5. Validate the returned object explicitly
    Booking.model_validate(original_booking)
    print("--- 5. Validated Original Object ---")
    print(repr(original_booking))

    # 6. Convert it to a Python dictionary using model_dump()
    booking_dict = original_booking.model_dump()
    print("\n--- 6. Serialized Dictionary (model_dump) ---")
    print(booking_dict)

    # 7. Convert it to a JSON string using model_dump_json()
    booking_json = original_booking.model_dump_json(indent=2)
    print("\n--- 7. Serialized JSON (model_dump_json) ---")
    print(booking_json)

    # 8. Reconstruct the object from dictionary using model_validate()
    from_dict_booking = Booking.model_validate(booking_dict)
    print("\n--- 8. Reconstructed from Dict (model_validate) ---")
    print(repr(from_dict_booking))

    # 9. Reconstruct the object from JSON using model_validate_json()
    from_json_booking = Booking.model_validate_json(booking_json)
    print("\n--- 9. Reconstructed from JSON (model_validate_json) ---")
    print(repr(from_json_booking))

    # 10. Compare the original and reconstructed objects
    print("\n--- 10. Object Comparisons ---")
    print(f"original == from_dict : {original_booking == from_dict_booking}")
    print(f"original == from_json : {original_booking == from_json_booking}")
    print(f"from_dict == from_json: {from_dict_booking == from_json_booking}")

    # 11. Demonstrate one invalid input and catch ValidationError
    print("\n--- 11. Invalid Input Demonstration ---")
    invalid_payload = {
        "customer_name": "Ali123",
        "customer_email": "not-an-email",
        "court_name": "Court A",
        "booking_date": "2020-01-01",
        "duration_hours": -2,
        "total_price": 0,
    }

    try:
        Booking.model_validate(invalid_payload)
    except ValidationError as exc:
        print(f"Caught ValidationError ({exc.error_count()} errors):")
        for err in exc.errors():
            field = " -> ".join(str(loc) for loc in err["loc"]) or "model"
            print(f"  - [{field}]: {err['msg']}")


if __name__ == "__main__":
    main()