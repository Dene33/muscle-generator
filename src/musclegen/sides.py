import re

LEFT_BODY = re.compile(r"(^|_)(l|L)(_|$)|left|Left|_l\d*$|^L[A-Z]")
LEFT_MUSCLE = re.compile(r"(^|_)(l|L)_|_l$|_L$|_left")
RIGHT_BODY = re.compile(r"(_r$|^r_|R$|_R_|right)", re.I)


def base_name(name: str) -> str:
    name = re.sub(r"^m_", "", name)
    name = re.sub(r"_tendon$", "", name)
    name = re.sub(r"\(\d\)", "", name)
    return re.sub(r"(^[rR]_|_[rR]$|_R\d?$|^right_|^t_left_|^t_right_)", "", name)
