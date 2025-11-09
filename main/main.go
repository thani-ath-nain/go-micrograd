package main

import (
	"fmt"
	"micrograd/autograd"
)

func main() {
	// Example: w = (a + b) * ReLU(c)
	a := autograd.NewValue(1.0)
	b := autograd.NewValue(5.0)
	c := autograd.NewValue(-4.0) // This value will be clipped by ReLU

	d := a.Add(b) // d = 6.0
	r := c.Relu() // r = 0.0 (since -4.0 < 0)
	w := d.Add(r) // w = 6.0 + 0.0 = 6.0

	fmt.Println("Before Backward Pass:")
	fmt.Printf("d: %s\n", d)
	fmt.Printf("r: %s\n", r)
	fmt.Printf("w: %s\n", w)
	fmt.Printf("c: %s\n", c)

	w.Backward()

	fmt.Println("\nAfter Backward Pass:")
	fmt.Printf("w: %s\n", w)
	fmt.Printf("d: %s\n", d)
	fmt.Printf("r: %s\n", r)
	fmt.Printf("a: %s\n", a)
	fmt.Printf("b: %s\n", b)
	// c.data was -4.0. r.data was 0.0. The gradient through ReLU is 0.
	fmt.Printf("c: %s\n", c) // c.grad should be 0.0

}
