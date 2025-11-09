package autograd

type ValueOption func(*Value)

func WithChildren(children ...*Value) ValueOption {
	return func(v *Value) {
		for _, child := range children {
			v.prev[child] = struct{}{}
		}
	}
}

func WithOp(op string) ValueOption {
	return func(v *Value) {
		v.op = op
	}
}
