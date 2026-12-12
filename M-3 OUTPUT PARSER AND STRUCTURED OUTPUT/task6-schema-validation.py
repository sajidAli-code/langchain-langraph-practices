from datetime import date
from typing import Self
from pydantic import (
    BaseModel,
    EmailStr,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)


# 1, 2 & 3. Define the Booking model with Field() constraints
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
        default="Court A",
        min_length=2,
        max_length=50,
        description="Name of the booked court",
    )
    booking_date: date = Field(
        description="Booking date in YYYY-MM-DD format",
    )
    duration_hours: int = Field(
        gt=0,
        le=12,
        description="Duration in hours (must be between 1 and 12)",
    )
    total_price: float = Field(
        gt=0,
        description="Total booking price (must be greater than 0)",
    )

    # 4. Field validator for customer_name
    @field_validator("customer_name")
    @classmethod
    def validate_customer_name(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned.replace(" ", "").isalpha():
            raise ValueError(
                "customer_name must contain only alphabetic characters and spaces."
            )
        if len(cleaned.split()) < 2:
            raise ValueError(
                "customer_name must include both first and last name."
            )
        return cleaned.title()

    # 5. Model validator to reject past booking dates
    @model_validator(mode="after")
    def reject_past_booking_date(self) -> Self:
        if self.booking_date < date.today():
            raise ValueError(
                f"booking_date ({self.booking_date}) cannot be in the past "
                f"(today is {date.today()})."
            )
        return self


# 6. Helper function to validate and handle ValidationError cleanly
def create_booking(case_title: str, payload: dict) -> None:
    print(f"\n=== {case_title} ===")
    try:
        booking = Booking(**payload)
        print("Status: VALID")
        print("Parsed Object:", repr(booking))
        print("JSON Output:\n", booking.model_dump_json(indent=2))
    except ValidationError as exc:
        print("Status: INVALID (ValidationError caught)")
        for err in exc.errors():
            field = " -> ".join(str(loc) for loc in err["loc"]) or "model"
            print(f"  - [{field}]: {err['msg']}")


# 7. Run test cases
if __name__ == "__main__":
    # Case 1: Valid booking (future date, cleanable name formatting)
    valid_data = {
        "customer_name": "  ali khan  ",
        "customer_email": "ali@example.com",
        "court_name": "Court A",
        "booking_date": "2026-12-25",
        "duration_hours": 2,
        "total_price": 5000.0,
    }
    create_booking("Test Case 1: Valid Booking", valid_data)

    # Case 2: Invalid email and non-positive duration
    invalid_email_duration_data = {
        "customer_name": "Sara Ahmed",
        "customer_email": "sara-invalid-email",
        "court_name": "Court B",
        "booking_date": "2026-12-25",
        "duration_hours": 0,
        "total_price": 2500.0,
    }
    create_booking(
        "Test Case 2: Invalid Email & Duration",
        invalid_email_duration_data,
    )

    # Case 3: Past booking date
    past_date_data = {
        "customer_name": "Usman Tariq",
        "customer_email": "usman@example.com",
        "court_name": "Court A",
        "booking_date": "2026-12-05",
        "duration_hours": 3,
        "total_price": 7500.0,
    }
    create_booking("Test Case 3: Past Booking Date", past_date_data)