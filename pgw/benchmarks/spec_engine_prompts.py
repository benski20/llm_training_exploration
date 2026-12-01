"""Public prompts of ``spec_engine_bench.py``: three kinds of text, an evaluation set and a separate calibration set.

* ``chat``: open questions (nothing to copy from);
* ``extract``: document question answering / extraction where the answer quotes spans of a given passage;
* ``code``: code editing (the answer repeats most of the given code with a change).

Written for this benchmark (no dataset licence involved). ``PROMPTS[kind]`` is the evaluation set,
``CALIBRATION[kind]`` the prompts the score-to-acceptance tables are measured on.
"""

from __future__ import annotations

_PASSAGES = {
    "harbor": (
        "The harbor authority's annual report for 2023 states that container traffic rose by 4.2 percent to 1.38 "
        "million units, while bulk cargo fell by 6 percent because the cement plant in the northern basin closed in "
        "March. The authority spent 21 million euros on dredging the main channel to a depth of 14.5 metres, which "
        "allows ships of up to 9,000 units to call without waiting for high tide. Two new electric cranes entered "
        "service on quay 7 in September. The report warns that the rail link to the inland terminal is at 92 percent "
        "of its capacity and that a second track, estimated at 60 million euros, cannot be finished before 2028. "
        "Pilotage fees were left unchanged for the third year in a row."
    ),
    "lease": (
        "This lease starts on 1 February 2025 and runs for an initial term of thirty-six months. The monthly rent is "
        "2,450 dollars, payable in advance on the first business day of each month. The tenant shall pay a security "
        "deposit equal to two months' rent before receiving the keys. Either party may end the lease after the "
        "initial term by giving ninety days' written notice. The tenant may not sublet the premises without the "
        "landlord's prior written consent, which shall not be unreasonably withheld. The landlord is responsible for "
        "repairs to the roof, the heating system and the lift; the tenant is responsible for all other repairs "
        "costing less than 500 dollars per incident. Rent increases are limited to the change in the consumer "
        "price index, applied once a year on the anniversary of the start date."
    ),
    "trial": (
        "In the trial, 412 adults with moderate seasonal allergy were assigned at random to the new nasal spray or "
        "to a placebo for six weeks. The primary outcome was the change in the total symptom score, which ranges "
        "from 0 to 24. Scores fell by 5.1 points in the spray group and by 3.2 points in the placebo group, a "
        "difference of 1.9 points (95 percent confidence interval 1.1 to 2.7). Nosebleeds were reported by 7 percent "
        "of participants using the spray and 3 percent of those using the placebo. Nineteen participants withdrew "
        "before week six, eleven of them from the placebo group. The authors note that the trial was too short to "
        "assess effects over a whole pollen season and that all participants were recruited in one city."
    ),
    "outage": (
        "At 02:14 UTC on 9 May the primary database cluster in the Frankfurt region stopped accepting writes after "
        "a routine certificate rotation replaced the replication certificate with one that had the wrong subject "
        "name. Read traffic continued from the replicas. The on-call engineer was paged at 02:17 and declared an "
        "incident at 02:26. The first attempt to roll back the certificate failed because the deployment tool "
        "cached the new one. Writes were restored at 03:41 after the certificate was replaced by hand on all five "
        "nodes. About 18,000 write requests failed during the outage; none were lost after clients retried. The "
        "team will add a pre-flight check of the subject name and remove the cache from the deployment tool by "
        "the end of June."
    ),
    "museum": (
        "The city museum will close its east wing from 3 June to 30 September for the replacement of the glass "
        "roof. During the closure the medieval collection moves to rooms 12 to 15 on the first floor, and the "
        "coin cabinet will not be on display. Opening hours stay the same: Tuesday to Sunday from 10:00 to 18:00, "
        "and until 21:00 on Thursdays. Admission is reduced from 12 to 9 euros while the wing is closed; visitors "
        "under 18 continue to enter free of charge. Guided tours in English take place on Saturdays at 14:00 and "
        "must be booked two days ahead. The museum cafe remains open, but the terrace is used as a storage area "
        "for the building works."
    ),
}

_CODE = {
    "inventory": '''class Inventory:
    def __init__(self):
        self.items = {}

    def add(self, name, quantity, price):
        if name in self.items:
            self.items[name]["quantity"] += quantity
        else:
            self.items[name] = {"quantity": quantity, "price": price}

    def remove(self, name, quantity):
        if name not in self.items:
            raise KeyError(name)
        self.items[name]["quantity"] -= quantity
        if self.items[name]["quantity"] <= 0:
            del self.items[name]

    def total_value(self):
        total = 0
        for item in self.items.values():
            total += item["quantity"] * item["price"]
        return total
''',
    "parse": '''def parse_log_line(line):
    parts = line.strip().split(" ")
    timestamp = parts[0] + " " + parts[1]
    level = parts[2]
    message = " ".join(parts[3:])
    return {"timestamp": timestamp, "level": level, "message": message}


def count_levels(path):
    counts = {}
    with open(path) as handle:
        for line in handle:
            entry = parse_log_line(line)
            counts[entry["level"]] = counts.get(entry["level"], 0) + 1
    return counts
''',
    "retry": '''import time


def fetch_with_retry(fetch, url, attempts=3, delay=1.0):
    last_error = None
    for attempt in range(attempts):
        try:
            return fetch(url)
        except ConnectionError as error:
            last_error = error
            time.sleep(delay)
    raise last_error


def fetch_all(fetch, urls):
    results = []
    for url in urls:
        results.append(fetch_with_retry(fetch, url))
    return results
''',
    "matrix": '''function transpose(matrix) {
  const rows = matrix.length;
  const cols = matrix[0].length;
  const result = [];
  for (let c = 0; c < cols; c++) {
    const row = [];
    for (let r = 0; r < rows; r++) {
      row.push(matrix[r][c]);
    }
    result.push(row);
  }
  return result;
}

function multiply(a, b) {
  const result = [];
  for (let i = 0; i < a.length; i++) {
    const row = [];
    for (let j = 0; j < b[0].length; j++) {
      let sum = 0;
      for (let k = 0; k < b.length; k++) {
        sum += a[i][k] * b[k][j];
      }
      row.push(sum);
    }
    result.push(row);
  }
  return result;
}
''',
    "queue": '''from collections import deque


class TaskQueue:
    def __init__(self, limit):
        self.limit = limit
        self.tasks = deque()

    def push(self, task):
        if len(self.tasks) >= self.limit:
            return False
        self.tasks.append(task)
        return True

    def pop(self):
        if not self.tasks:
            return None
        return self.tasks.popleft()

    def size(self):
        return len(self.tasks)
''',
}


def _u(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


def _doc(key: str, ask: str) -> list[dict[str, str]]:
    return _u(f"Text:\n{_PASSAGES[key]}\n\n{ask} Answer by quoting the relevant sentences of the text word for word.")


def _edit(key: str, ask: str) -> list[dict[str, str]]:
    return _u(f"{ask} Return the complete updated code and nothing else.\n\n```\n{_CODE[key]}```")


PROMPTS: dict[str, list[list[dict[str, str]]]] = {
    "chat": [
        _u("Why do airplanes fly at around ten kilometres altitude instead of higher or lower?"),
        _u("I have three days in Lisbon in November. What would you suggest I do?"),
        _u("Explain what a mortgage offset account is and who benefits from one."),
        _u("What are the main differences between a virus and a bacterium?"),
        _u("How should I prepare for a job interview for a team lead position?"),
        _u("Give me a short history of the bicycle."),
        _u("What causes inflation, and why do central banks raise interest rates against it?"),
        _u("Can you explain how noise-cancelling headphones work?"),
        _u("What should I think about before adopting a rescue dog?"),
        _u("Describe how a bill becomes law in a parliamentary system."),
    ],
    "extract": [
        _doc("harbor", "Why did bulk cargo fall, and what was spent on dredging?"),
        _doc("harbor", "What does the report say about the rail link?"),
        _doc("lease", "Who is responsible for which repairs?"),
        _doc("lease", "How can the lease be ended, and what are the rules on subletting?"),
        _doc("trial", "What was the primary outcome and what was the result?"),
        _doc("trial", "Which limitations do the authors mention, and how many participants withdrew?"),
        _doc("outage", "What caused the outage and when were writes restored?"),
        _doc("outage", "What will the team change, and how many requests failed?"),
        _doc("museum", "What changes for visitors during the closure regarding prices and opening hours?"),
        _doc("museum", "Where is the medieval collection during the works, and what about guided tours?"),
    ],
    "code": [
        _edit("inventory", "Add type hints to every method."),
        _edit("inventory", "Make remove() raise ValueError when quantity is larger than the stock."),
        _edit("parse", "Make parse_log_line return None for lines with fewer than four parts, and skip them in "
                       "count_levels."),
        _edit("parse", "Rename the variable handle to log_file and add a docstring to each function."),
        _edit("retry", "Double the delay after every failed attempt."),
        _edit("retry", "Add a parameter exceptions (default (ConnectionError,)) for the exception types to retry."),
        _edit("matrix", "Throw an Error in multiply when the dimensions do not match."),
        _edit("matrix", "Convert both functions to arrow functions assigned to const."),
        _edit("queue", "Add a peek() method that returns the next task without removing it."),
        _edit("queue", "Make push raise OverflowError instead of returning False when the queue is full."),
    ],
}

CALIBRATION: dict[str, list[list[dict[str, str]]]] = {
    "chat": [
        _u("What is the difference between weather and climate?"),
        _u("How do I start learning to play the piano as an adult?"),
        _u("Explain the rules of chess castling."),
        _u("Why is sleep important for memory?"),
        _u("What are the advantages and disadvantages of remote work?"),
        _u("How does a refrigerator keep food cold?"),
    ],
    "extract": [
        _doc("harbor", "How did container traffic change and what happened on quay 7?"),
        _doc("lease", "What does the lease say about the rent, the deposit and rent increases?"),
        _doc("trial", "Who took part in the trial and what side effects were reported?"),
        _doc("outage", "How did the incident unfold between 02:14 and 02:26?"),
        _doc("museum", "When is the east wing closed, and what happens to the coin cabinet and the cafe?"),
        _doc("lease", "When does the lease start and how long is the initial term?"),
    ],
    "code": [
        _edit("inventory", "Add a method count(name) that returns the quantity of an item or 0."),
        _edit("parse", "Use a collections.Counter in count_levels."),
        _edit("retry", "Log each failed attempt with the logging module."),
        _edit("matrix", "Add JSDoc comments to both functions."),
        _edit("queue", "Add a clear() method and a property is_full."),
        _edit("retry", "Rename fetch_all to fetch_many and make it return a dict from url to result."),
    ],
}
