import turtle

screen = turtle.Screen()
screen.title("Python Flower")
t = turtle.Turtle()
t.speed(0)

# Stem
t.pencolor("green")
t.pensize(6)
t.penup()
t.goto(0, -250)
t.pendown()
t.setheading(90)
t.forward(250)

# Petals
t.pensize(1)
t.color("deeppink", "pink")
for i in range(12):
    t.setheading(i * 30)
    t.begin_fill()
    for _ in range(2):
        t.circle(120, 60)
        t.left(120)
    t.end_fill()

# Centre
t.penup()
t.goto(0, -30)
t.setheading(0)
t.pendown()
t.color("orange", "yellow")
t.begin_fill()
t.circle(30)
t.end_fill()

t.hideturtle()
turtle.done()
