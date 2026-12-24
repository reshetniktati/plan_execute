import pytest

from uuid import UUID
from pydantic import ValidationError

from tools import (
    get_destination_info,
    search_hotels,
    search_flights,
    calculate_total_budget,
    book_hotel
)

@pytest.mark.parametrize(
    "city",
    ["paris", "Paris", "PARIS", " Париж "]
)
def test_get_destination_info(city):
    """Перевіряє пошук та нормалізацію назви міста."""

    result = get_destination_info.invoke({
        "city": city
    })

    assert result["city"] == "Paris"
    assert result["country"] == "France"
    assert result["currency"] == "EUR"
    assert result["daily_expenses_usd"] == 80
    assert result["source"] == "mock_destinations"


def test_invalid_destination():
    """Перевіряє відхилення невідомого міста."""

    with pytest.raises(ValidationError):
        get_destination_info.invoke({
            "city": "Unknown City"
        })

def test_search_hotels():
    """Перевіряє отримання всіх готелів Парижа."""

    result = search_hotels.invoke({
        "city": "paris"
    })

    assert result["total_found"] == 3
    assert len(result["hotels"]) == 3
    assert result["source"] == "mock_hotels"


def test_search_hotels_price_filter():
    """Перевіряє фільтрацію готелів за ціною."""

    result = search_hotels.invoke({
        "city": "paris",
        "max_price_usd": 100
    })

    assert result["total_found"] == 1
    assert result["hotels"][0]["name"] == "Paris Budget Hotel"
    assert result["hotels"][0]["price_usd"] == 80


def test_search_hotels_sorted_by_price():
    """Перевіряє сортування готелів за ціною."""

    result = search_hotels.invoke({
        "city": "paris"
    })

    prices = [
        hotel["price_usd"]
        for hotel in result["hotels"]
    ]

    assert prices == sorted(prices)


def test_search_hotels_no_results():
    """Перевіряє відсутність готелів у межах бюджету."""

    result = search_hotels.invoke({
        "city": "paris",
        "max_price_usd": 10
    })

    assert result["total_found"] == 0
    assert result["hotels"] == []


def test_search_hotels_invalid_city():
    """Перевіряє валідацію міста."""

    with pytest.raises(ValidationError):
        search_hotels.invoke({
            "city": "Unknown City"
        })

def test_search_flights():
    """Перевіряє пошук авіарейсів."""

    result = search_flights.invoke({
        "origin": "istanbul",
        "destination": "paris"
    })

    assert result["total_found"] == 2
    assert result["source"] == "mock_flights"


def test_search_flights_price_filter():
    """Перевіряє фільтрацію авіарейсів за ціною."""

    result = search_flights.invoke({
        "origin": "istanbul",
        "destination": "paris",
        "max_price_usd": 150
    })

    assert result["total_found"] == 1
    assert result["flights"][0]["airline"] == "Pegasus Airlines"
    assert result["flights"][0]["price_usd"] == 140


def test_search_flights_sorted_by_price():
    """Перевіряє сортування авіарейсів."""

    result = search_flights.invoke({
        "origin": "istanbul",
        "destination": "paris"
    })

    prices = [
        flight["price_usd"]
        for flight in result["flights"]
    ]

    assert prices == sorted(prices)


def test_search_flights_no_results():
    """Перевіряє відсутність доступних рейсів."""

    result = search_flights.invoke({
        "origin": "istanbul",
        "destination": "paris",
        "max_price_usd": 50
    })

    assert result["total_found"] == 0
    assert result["flights"] == []


def test_search_flights_same_city():
    """Перевіряє заборону однакових міст."""

    with pytest.raises(ValidationError):
        search_flights.invoke({
            "origin": "paris",
            "destination": "paris"
        })

def test_calculate_total_budget():
    """Перевіряє розрахунок бюджету подорожі."""

    result = calculate_total_budget.invoke({
        "days": 5,
        "nights": 4,
        "hotel_price_usd": 80,
        "daily_expenses_usd": 80,
        "flight_price_usd": 290
    })

    assert result["accommodation_usd"] == 320
    assert result["daily_expenses_total_usd"] == 400
    assert result["flight_price_usd"] == 290
    assert result["total_budget_usd"] == 1010
    assert result["source"] == "budget_calculator"


def test_calculate_budget_invalid_days():
    """Перевіряє некоректну тривалість подорожі."""

    with pytest.raises(ValidationError):
        calculate_total_budget.invoke({
            "days": 0,
            "nights": 4,
            "hotel_price_usd": 80,
            "daily_expenses_usd": 80,
            "flight_price_usd": 290
        })


def test_calculate_budget_negative_price():
    """Перевіряє заборону від'ємної ціни."""

    with pytest.raises(ValidationError):
        calculate_total_budget.invoke({
            "days": 5,
            "nights": 4,
            "hotel_price_usd": -80,
            "daily_expenses_usd": 80,
            "flight_price_usd": 290
        })

@pytest.mark.parametrize(
    "nights, expected_total",
    [
        (1, 70),
        (3, 210),
        (5, 350),
        (30, 2100)
    ]
)
def test_book_hotel(nights, expected_total):
    """Перевіряє симуляцію бронювання."""

    result = book_hotel.invoke({
        "city": "rome",
        "hotel_name": "Rome Inn",
        "nights": nights
    })

    assert result["status"] == "confirmed"
    assert result["city"] == "rome"
    assert result["hotel_name"] == "Rome Inn"
    assert result["nights"] == nights
    assert result["price_per_night_usd"] == 70
    assert result["total_price_usd"] == expected_total
    assert result["simulated"] is True
    assert result["source"] == "mock_booking"

    # Перевіряємо валідність ідентифікатора
    assert UUID(result["booking_id"]).version == 4


@pytest.mark.parametrize(
    "nights",
    [0, -1, 31]
)
def test_book_hotel_invalid_nights(nights):
    """Перевіряє граничні значення кількості ночей."""

    with pytest.raises(ValidationError):
        book_hotel.invoke({
            "city": "rome",
            "hotel_name": "Rome Inn",
            "nights": nights
        })


def test_book_unknown_hotel():
    """Перевіряє бронювання неіснуючого готелю."""

    with pytest.raises(
        ValueError,
        match="не знайдено"
    ):
        book_hotel.invoke({
            "city": "rome",
            "hotel_name": "Unknown Hotel",
            "nights": 3
        })


def test_book_hotel_unique_ids():
    """Перевіряє унікальність ідентифікаторів."""

    args = {
        "city": "rome",
        "hotel_name": "Rome Inn",
        "nights": 3
    }

    first = book_hotel.invoke(args)
    second = book_hotel.invoke(args)

    assert first["booking_id"] != second["booking_id"]