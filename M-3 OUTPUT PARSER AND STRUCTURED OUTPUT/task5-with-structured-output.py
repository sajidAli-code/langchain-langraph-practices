from langchain_openai import ChatOpenAI
from pydantic import BaseModel, EmailStr, Field
from dotenv import load_dotenv

load_dotenv()

# 1 & 2. Define the Pydantic model with field types and constraints
class Booking(BaseModel):
    customer_name: str = Field(description="Full name of the customer")
    customer_email: EmailStr = Field(description="Email address of the customer")
    court_name: str = Field(
        description="Name of the booked court only (e.g., 'Court A')"
    )
    booking_date: str = Field(description="Date of the booking")
    duration_hours: int = Field(
        gt=0, description="Duration of the booking in hours (must be > 0)"
    )
    total_price: float = Field(
        gt=0, description="Total booking price as a numeric value (must be > 0)"
    )


def main() -> None:
    # 3. Initialize ChatOpenAI (requires OPENAI_API_KEY in environment)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # 4. Bind the Pydantic schema using with_structured_output()
    structured_llm = llm.with_structured_output(Booking)

    # 5. Extract booking information from unstructured text
    sample_input = (
        "Ali Khan booked Court A at Lahore Sports Arena.\n"
        "His email is ali@example.com.\n"
        "The booking date is December 5, 2026.\n"
        "He booked the court for 2 hours.\n"
        "The total booking price is 5000 PKR."
    )

    booking: Booking = structured_llm.invoke(sample_input)

    # 6. Print the returned Pydantic object
    print("--- Pydantic Object ---")
    print(repr(booking))

    # 7. Access individual fields
    print("\n--- Individual Fields ---")
    print(f"Customer Name : {booking.customer_name}")
    print(f"Customer Email: {booking.customer_email}")
    print(f"Court Name    : {booking.court_name}")
    print(f"Booking Date  : {booking.booking_date}")
    print(f"Duration (hrs): {booking.duration_hours}")
    print(f"Total Price   : {booking.total_price}")

    # 8. Serialize using model_dump() (returns a Python dict)
    print("\n--- Serialized Dictionary (model_dump) ---")
    booking_dict = booking.model_dump()
    print(booking_dict)

    # 9. Serialize using model_dump_json() (returns a JSON string)
    print("\n--- Serialized JSON (model_dump_json) ---")
    booking_json = booking.model_dump_json(indent=2)
    print(booking_json)


if __name__ == "__main__":
    main()