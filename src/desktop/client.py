"""HTTP-клиент сервиса. Все обращения к сети окна собраны здесь.

Любой сбой превращается в ApiError с текстом для человека: что случилось и что делать.
"""
import os
from urllib.parse import quote

import httpx

DEFAULT_URL = "http://127.0.0.1:8000"


class ApiError(Exception):
    pass


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 10.0):
        self.base_url = (base_url or os.environ.get("API_URL", DEFAULT_URL)).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs):
        url = self.base_url + path
        try:
            response = httpx.request(method, url, timeout=self.timeout, **kwargs)
        except httpx.ConnectError:
            raise ApiError(f"Сервер {self.base_url} недоступен. "
                           "Запустите сервис, см. README.") from None
        except httpx.TimeoutException:
            raise ApiError(f"Сервер не ответил за {self.timeout:.0f} с") from None
        except (httpx.InvalidURL, httpx.UnsupportedProtocol):
            raise ApiError(f"Неверный адрес сервера: {self.base_url}. "
                           "Проверьте переменную окружения API_URL, см. README.") from None
        except httpx.RemoteProtocolError:
            raise ApiError(f"По адресу {self.base_url} отвечает не наш сервис. "
                           "Проверьте адрес в API_URL и запустите сервис, см. README.") from None
        except httpx.HTTPError as error:
            raise ApiError(f"Сбой связи с сервером {self.base_url}: {error}") from None
        try:
            body = response.json()
        except ValueError:
            raise ApiError(f"Сервер {self.base_url} ответил не в формате JSON (код "
                           f"{response.status_code}). Проверьте адрес в API_URL.") from None
        if response.status_code >= 400:
            detail = body.get("detail", "") if isinstance(body, dict) else ""
            if isinstance(detail, list):
                detail = "неверные поля: " + ", ".join(str(item["loc"][-1]) for item in detail)
            raise ApiError(f"Ошибка {response.status_code}: {detail}")
        return body

    def health(self):
        return self._request("GET", "/health")

    def group_stats(self, name: str):
        return self._request("GET", "/groups/" + quote(name, safe="") + "/stats")

    def top_features(self, limit=10):
        return self._request("GET", "/features/top", params={"limit": limit})

    def predict(self, payload: dict):
        return self._request("POST", "/predict", json=payload)
