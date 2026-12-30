import math

def distance(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)


def calculate_angle(a, b, c):
    cosineb = (-b**2 + a**2 + c**2) / (2*a*c)
    angleb = math.degrees(math.acos(cosineb))
    return angleb
