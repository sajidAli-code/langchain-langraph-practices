
from typing import Optional
from pydantic import BaseModel, Field, ValidationError

class Product(BaseModel):
    name: str
    quantity: int = Field(gt=0, description="Quantity must be greater than zero")
    unit_price: float = Field(gt=0, description="Unit price must be greater than zero")


class Shipping(BaseModel):
    city: str
    address: Optional[str] = None


class Order(BaseModel):
    customer_name: str
    products: list[Product]
    shipping: Shipping


print("\n========== JSON SCHEMA ==========")

schema = Order.model_json_schema()

print(schema)

print("\n========== CREATE ORDER ==========")

order = Order(
    customer_name="Ahmed",
    products=[
        Product(
            name="Nike shoes",
            quantity=2,
            unit_price=5000
        ),
        Product(
            name="Sports bag",
            quantity=1,
            unit_price=2500
        )
    ],
    shipping=Shipping(
        city="Lahore"
    )
)

print("Order created successfully!")

print("\n========== MODEL DUMP ==========")

print(order.model_dump())


print("\n========== JSON SERIALIZATION ==========")

print(order.model_dump_json(indent=2))


print("\n========== ACCESS ORDER INFORMATION ==========")

print("Customer Name:", order.customer_name)

print("First Product Name:", order.products[0].name)

print("First Product Quantity:", order.products[0].quantity)

print("Shipping City:", order.shipping.city)


print("\n========== VALIDATION TESTING ==========")
# Test 1: Negative Product Quantity

try:
    Product(
        name="Nike shoes",
        quantity=-2,
        unit_price=5000
    )

except ValidationError as e:
    print("\nTest 1: Negative Quantity")
    print(e)


# Test 2: Zero Product Price

try:
    Product(
        name="Sports bag",
        quantity=1,
        unit_price=0
    )

except ValidationError as e:
    print("\nTest 2: Zero Product Price")
    print(e)


# Test 3: Missing Required Shipping Field

try:
    Shipping(
        address="Street 10, Lahore"
    )

except ValidationError as e:
    print("\nTest 3: Missing Shipping City")
    print(e)


print("\n========== ASSIGNMENT COMPLETED ==========")
