from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, ConfigDict, model_validator
from knowledge import search_knowledge
from uuid import uuid4

CITY_ALIASES = {
    "анталія": "antalya",
    "париж": "paris",
    "рим": "rome",
    "roma": "rome",
    "лондон": "london",
    "стамбул": "istanbul",
    "istanbul": "istanbul",
    "i̇stanbul": "istanbul"
}

# тестові дані для різних міст та їхніх щоденних витрат у доларах США
DESTINATIONS = {
    "antalya": {
        "city": "Antalya",
        "country": "Türkiye",
        "currency": "TRY",
        "daily_expenses_usd": 40,
    },
    "paris": {
        "city": "Paris",
        "country": "France",
        "currency": "EUR",
        "daily_expenses_usd": 80,
    },
    "rome": {
        "city": "Rome",
        "country": "Italy",
        "currency": "EUR",
        "daily_expenses_usd": 60,
    },
    "london": {
        "city": "London",
        "country": "United Kingdom",
        "currency": "GBP",
        "daily_expenses_usd": 100,
    },
    "istanbul": {
        "city": "Istanbul",
        "country": "Türkiye",
        "currency": "TRY",
        "daily_expenses_usd": 45,
    },
}


HOTELS = {
    "antalya": [
        {"name": "Sun Hotel", "price_usd": 50, "rating": 4.1},
        {"name": "Sea Resort", "price_usd": 90, "rating": 4.5},
        {"name": "Luxury Palace", "price_usd": 180, "rating": 4.9},
    ],
    "paris": [
        {"name": "Paris Budget Hotel", "price_usd": 80, "rating": 3.8},
        {"name": "Central Paris Hotel", "price_usd": 150, "rating": 4.5},
        {"name": "Grand Paris Hotel", "price_usd": 300, "rating": 4.9},
    ],
    "rome": [
        {"name": "Rome Inn", "price_usd": 70, "rating": 4.0},
        {"name": "Roma Palace", "price_usd": 120, "rating": 4.6},
    ],
    "london": [
        {"name": "London Inn", "price_usd": 100, "rating": 4.0},
        {"name": "Royal Hotel", "price_usd": 200, "rating": 4.7},
    ],
    "istanbul": [
        {"name": "Bosphorus Inn", "price_usd": 60, "rating": 4.2},
        {"name": "Istanbul Palace", "price_usd": 110, "rating": 4.7},
    ],
}


FLIGHTS = [
    {
        "origin": "istanbul",
        "destination": "paris",
        "airline": "Turkish Airlines",
        "price_usd": 220,
        "duration_minutes": 220,
    },
    {
        "origin": "istanbul",
        "destination": "paris",
        "airline": "Pegasus Airlines",
        "price_usd": 140,
        "duration_minutes": 230,
    },
    {
        "origin": "istanbul",
        "destination": "rome",
        "airline": "Turkish Airlines",
        "price_usd": 180,
        "duration_minutes": 160,
    },
    {
        "origin": "istanbul",
        "destination": "london",
        "airline": "Turkish Airlines",
        "price_usd": 250,
        "duration_minutes": 250,
    },
    {
        "origin": "antalya",
        "destination": "paris",
        "airline": "SunExpress",
        "price_usd": 160,
        "duration_minutes": 240,
    },
    {
        "origin": "antalya",
        "destination": "london",
        "airline": "Pegasus Airlines",
        "price_usd": 190,
        "duration_minutes": 260,
    },
    {
        "origin": "paris",
        "destination": "istanbul",
        "airline": "Turkish Airlines",
        "price_usd": 210,
        "duration_minutes": 210,
    },
    {
        "origin": "paris",
        "destination": "istanbul",
        "airline": "Pegasus Airlines",
        "price_usd": 150,
        "duration_minutes": 220,
    },
]

def normalize_city(city: str) -> str:
    """Нормалізує назву міста."""

    normalized = city.strip().casefold()

    return CITY_ALIASES.get(
        normalized,
        normalized
    )

def validate_city(city: str) -> str:
    """Перевіряє наявність міста у базі даних."""

    normalized = normalize_city(city)

    if normalized not in DESTINATIONS:
        raise ValueError(
            f"Місто '{city}' не знайдено "
            "у списку доступних міст."
        )

    return normalized


#==========================#
# Tools
#==========================#


# тул для отримання інформації про напрямок подорожі, включаючи країну та щоденні витрати

class DestinationInput(BaseModel):
    """Визначимо місто призначення, перевіримо, чи місто є дійсним."""

    model_config = ConfigDict(string_strip_whitespace=True)
    city: str = Field(description="Місто призначення для пошуку готелів та авіарейсів.")

    @field_validator("city")

    @classmethod
    def check_city(cls, value: str) -> str:
        return validate_city(value)
   

@tool(args_schema=DestinationInput)
def get_destination_info(city: str) -> dict:
        """Отримати інформацію про напрямок подорожі.
        Використовуйте, коли потрібно визначити країну,
        місцеву валюту або орієнтовні щоденні витрати.

        Повертає інформацію про місто та щоденні витрати
        на харчування і місцевий транспорт у USD,
        без урахування проживання.
        """

        return {
        **DESTINATIONS[city],
        "source": "mock_destinations",
    }
      


# тул для пошуку готелів у вказаному місті

class HotelSearchInput(BaseModel):
    """Визначимо місто призначення для пошуку готелів."""
    model_config = ConfigDict(string_strip_whitespace=True,  allow_inf_nan=False, extra="forbid")
    city: str = Field(description="Місто, в якому потрібно знайти готель")
    max_price_usd: float | None = Field(default=None, description="Максимальна ціна за ніч у USD")

    @field_validator("city")
    @classmethod
    def check_city(cls, value: str) -> str:
        return validate_city(value)

    @field_validator("max_price_usd")
    @classmethod
    def check_max_price(cls, value: float) -> float:
        if value is not None and value <= 0:
            raise ValueError("Бюджет готелю має бути більшим за 0")
        return value

@tool(args_schema=HotelSearchInput)
def search_hotels(city: str, max_price_usd: float) -> str:
    """Знайти готелі відповідно до бюджету користувача.

    Використовуйте, коли користувач шукає проживання
    або планує бюджет подорожі.

    Бюджет передається у USD за одну ніч.
    Результати сортуються від найдешевшого готелю.
    """
    hotels = HOTELS.get(city, [])
    if max_price_usd is not None:
        hotels = [hotel for hotel in hotels if hotel["price_usd"] <= max_price_usd]

    hotels.sort(key=lambda hotel: hotel["price_usd"])

    return {
        "city": city,
        "max_price_usd": max_price_usd,
        "hotels": hotels,
        "total_found": len(hotels),
        "source": "mock_hotels",
    }


# тул для пошуку авіарейсів у вказаноме місто

class FlightSearchInput(BaseModel):
    """Визначимо місто призначення для пошуку авіарейсів."""
    model_config = ConfigDict(string_strip_whitespace=True,  allow_inf_nan=False)

    origin: str = Field(description="Місто, з якого відправляється рейс")
    destination: str = Field(description="Місто, в яке потрібно знайти авіарейси")
    max_price_usd: float | None = Field(default=None, description="Максимальна ціна авіаквитка у USD")

    @field_validator("origin", "destination")
    @classmethod
    def check_cities(cls, value: str) -> str:
        return validate_city(value)

    @field_validator("max_price_usd")
    @classmethod
    def check_max_price(cls, value: float) -> float:
        if value is not None and value <= 0:
            raise ValueError("Бюджет авіаквитка має бути більшим за 0")
        return value

    @model_validator(mode="after")
    def check_route(self):

        if self.origin == self.destination:
            raise ValueError(
                "Міста відправлення та призначення "
                "повинні відрізнятися"
            )

        return self

@tool(args_schema=FlightSearchInput)
def search_flights(origin: str, destination: str, max_price_usd: float) -> str:
    """Знайти авіарейси відповідно до бюджету користувача.

    Використовуйте, коли користувач шукає авіаквитки
    або планує бюджет подорожі.

    Бюджет передається у USD за один квиток.
    Результати сортуються від найдешевшого рейсу.
    """
    flights = [flight for flight in FLIGHTS if flight["origin"] == origin and flight["destination"] == destination]
    if max_price_usd is not None:
        flights = [flight for flight in flights if flight["price_usd"] <= max_price_usd]

    flights.sort(key=lambda flight: flight["price_usd"])

    return {
        "origin": origin,
        "destination": destination,
        "max_price_usd": max_price_usd,
        "flights": flights,
        "total_found": len(flights),
        "source": "mock_flights",
    }


# тул для розрахунку загальної вартості подорожі, включаючи проживання, авіаквитки та щоденні витрати

class TotalPriceInput(BaseModel):
    """Визначимо параметри для розрахунку загальної вартості подорожі."""
    model_config = ConfigDict(string_strip_whitespace=True,  allow_inf_nan=False)

    nights: int = Field(description="Кількість ночей у готелі")
    days: int = Field(description="Кількість днів подорожі")
    hotel_price_usd: float = Field(description="Ціна за ніч у готелі у USD")
    flight_price_usd: float = Field(description="Ціна авіаквитка у USD")
    daily_expenses_usd: float = Field(description="Щоденні витрати у USD")

    @field_validator("nights", "days", "hotel_price_usd", "flight_price_usd", "daily_expenses_usd")

    @classmethod
    def check_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Значення повинно бути більшим за 0")
        return value

    @classmethod
    def check_expenses(cls, value: float) -> float:

        if value < 0:
            raise ValueError(
                "Витрати не можуть бути від'ємними"
            )
        return value


@tool(args_schema=TotalPriceInput)
def calculate_total_budget(nights: int, days: int, hotel_price_usd: float, flight_price_usd: float, daily_expenses_usd: float) -> dict:
    """Розрахувати загальну вартість подорожі.

    Використовуйте, коли користувач хоче знати
    загальну вартість подорожі, включаючи проживання,
    авіаквитки та щоденні витрати.
    """
    accommodation = nights * hotel_price_usd
    daily_total = days * daily_expenses_usd

    total = (
        accommodation
        + daily_total
        + flight_price_usd
    )

    return {
        "days": days,
        "nights": nights,
        "accommodation_usd": round(accommodation, 2),
        "daily_expenses_total_usd": round(daily_total, 2),
        "flight_price_usd": round(flight_price_usd, 2),
        "total_budget_usd": round(total, 2),
        "source": "budget_calculator",
    }

class BookHotelInput(BaseModel):
    """Вхідні параметри бронювання готелю."""

    model_config = ConfigDict(
        str_strip_whitespace=True
    )

    city: str = Field(
        description="Місто, у якому розташований готель"
    )

    hotel_name: str = Field(
        min_length=1,
        description="Назва готелю"
    )

    nights: int = Field(
        ge=1,
        le=30,
        description="Кількість ночей проживання"
    )

    @field_validator("city")
    @classmethod
    def validate_city_name(cls, value: str) -> str:
        return validate_city(value)


@tool(args_schema=BookHotelInput)
def book_hotel(
    city: str,
    hotel_name: str,
    nights: int
) -> dict:
    """
    Виконує симуляцію бронювання готелю.

    Ризикована операція, яка потребує
    підтвердження користувача перед виконанням.

    Не здійснює реальних платежів або бронювань.
    """

    hotels = HOTELS.get(city, [])

    hotel = next(
        (
            item
            for item in hotels
            if item["name"].casefold()
            == hotel_name.casefold()
        ),
        None
    )

    if hotel is None:
        raise ValueError(
            f"Готель '{hotel_name}' "
            f"не знайдено у місті '{city}'"
        )

    price_per_night = hotel["price_usd"]

    total_price = price_per_night * nights

    return {
        "booking_id": str(uuid4()),
        "status": "confirmed",
        "city": city,
        "hotel_name": hotel["name"],
        "nights": nights,
        "price_per_night_usd": price_per_night,
        "total_price_usd": total_price,
        "source": "mock_booking",
        "simulated": True
    }

TOOLS = [
    get_destination_info,
    search_hotels,
    search_flights,
    calculate_total_budget,
    search_knowledge,
    book_hotel
]