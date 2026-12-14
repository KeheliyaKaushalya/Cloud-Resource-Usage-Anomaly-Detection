"""Session-local cursor navigation; filters only change when submitted."""
from dataclasses import dataclass, field


@dataclass
class HistoryNavigator:
    filters: dict = field(default_factory=lambda: {"limit": 50})
    cursors: list = field(default_factory=lambda: [None])
    page: object = None

    def search(self, client, **filters):
        page = client.history(**filters)
        self.filters = dict(filters)
        self.cursors = [None]
        self.page = page

    def next(self, client):
        if self.page is None or self.page.next_before_id is None:
            return
        cursor = self.page.next_before_id
        page = client.history(**self.filters, before_id=cursor)
        self.cursors.append(cursor)
        self.page = page

    def previous(self, client):
        if len(self.cursors) <= 1:
            return
        page = client.history(**self.filters, before_id=self.cursors[-2])
        self.cursors.pop()
        self.page = page
