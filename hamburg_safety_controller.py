# angepasst mithilfe OpenAI

class HamburgSafetyController:

    MIN_KFZ_GREEN = 5
    FG_GREEN = 10
    MAX_FG_WAIT = 80
    K_F_TRANSITION = 5

    SIGNALS = {
        "startup": "rrr",
        "kfz": "GGr",
        "yellow": "yyr",
        "clear_kf": "rrr",
        "fg": "rrG",
        "clear_fk": "rrr",
        "redyellow": "uur"
    }

    TRANSITIONS = {
        "startup": (6, "kfz"),
        "yellow": (3, "clear_kf"),
        "clear_kf": (2, "fg"),
        "fg": (10, "clear_fk"),
        "clear_fk": (5, "redyellow"),
        "redyellow": (1, "kfz")
    }

    def __init__(self):
        self.reset()

    def reset(self):
        self.time = 0
        self.mode = "startup"
        self.elapsed = 0
        self.request_since = None
        self.served_requests = 0
        self.max_request_wait = 0
        self.forced_switches = 0

    @property
    def state(self):
        return self.SIGNALS[self.mode]

    @property
    def request_wait(self):
        if self.request_since is None:
            return 0
        return self.time - self.request_since

    def _enter(self, mode):
        self.mode = mode
        self.elapsed = 0

        if mode == "fg" and self.request_since is not None:

            wait = self.request_wait

            if wait > self.MAX_FG_WAIT:
                raise RuntimeError("FG-Wartezeit ueberschritten")

            self.max_request_wait = max(
                self.max_request_wait, wait
            )

            self.served_requests += 1
            self.request_since = None

    def step(self, action, pedestrian_demand):

        if action not in (0, 1):
            raise ValueError("Ungueltige Aktion")

        # Laufende Phasen und Uebergaenge abschliessen
        if self.mode in self.TRANSITIONS:

            duration, next_mode = self.TRANSITIONS[self.mode]

            if self.elapsed >= duration:
                self._enter(next_mode)

        # FG-Anforderung speichern
        if (
            pedestrian_demand
            and self.mode != "fg"
            and self.request_since is None
        ):
            self.request_since = self.time

        # Phasenwunsch des Agenten pruefen
        if (
            self.mode == "kfz"
            and self.elapsed >= self.MIN_KFZ_GREEN
            and self.request_since is not None
        ):

            forced = (
                self.request_wait >=
                self.MAX_FG_WAIT - self.K_F_TRANSITION
            )

            if action == 1 or forced:

                if forced and action == 0:
                    self.forced_switches += 1

                self._enter("yellow")

        if self.request_wait > self.MAX_FG_WAIT:
            raise RuntimeError("Offene FG-Anforderung ueber 80 s")

        state = self.state

        self.elapsed += 1
        self.time += 1

        return state
