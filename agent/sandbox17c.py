"""Phase 17C limits and idiomatic syntax for the restricted controller interpreter."""
from __future__ import annotations

import ast
import operator

from agent.sandbox16 import ALLOWED16, OPERATORS16, Evaluation16, Handoff16, Sandbox16, SandboxError16


CAUGHT17C = frozenset({"Exception","ValueError","TypeError","KeyError","IndexError","ZeroDivisionError",
                       "ArithmeticError","AttributeError"})
OPERATORS17C = {**OPERATORS16, ast.FloorDiv: operator.floordiv}
ALLOWED17C = (*ALLOWED16, ast.ListComp, ast.comprehension, ast.Try, ast.ExceptHandler, ast.FloorDiv, ast.Slice)


class Budget17C(SandboxError16):
    """The controller ran out of steps or time. A try block never absorbs it."""


class Evaluation17C(Evaluation16):
    fuel_start=2000
    api_limit=16
    size_limit=64
    infinite=True
    identity_any=True
    operators=OPERATORS17C

    def exhausted(self):
        return Budget17C("Controller budget exceeded")

    def arguments(self, values):
        return [self.bound(value,mutable=True,infinite=False) for value in values]

    def block(self, body):
        for node in body:
            if isinstance(node,ast.Try):
                self.check()
                try:
                    returned,value=self.block(node.body)
                except (Handoff16,Budget17C):
                    raise
                except (SandboxError16,ArithmeticError,IndexError,KeyError,TypeError,ValueError):
                    handler=node.handlers[0]
                    if handler.name:
                        self.values[handler.name]="error"
                    returned,value=self.block(handler.body)
                else:
                    if not returned:
                        returned,value=self.block(node.orelse)
            else:
                returned,value=super().block([node])
            if returned:
                return True,value
        return False,None

    def expr(self, n):
        if isinstance(n,ast.ListComp):
            self.check()
            return self.comprehension(n)
        if isinstance(n,ast.Subscript) and isinstance(n.slice,ast.Slice):
            self.check()
            source=self.expr(n.value)
            if type(source) not in (tuple,list,str):
                raise SandboxError16("Slices require a tuple, list or string")
            return self.bound(source[self.window(n.slice)],mutable=True)
        return super().expr(n)

    def window(self, node):
        parts=[]
        for part in (node.lower,node.upper,node.step):
            value=None if part is None else self.expr(part)
            if value is not None and type(value) is not int:
                raise SandboxError16("Slice bounds must be integers")
            parts.append(value)
        return slice(*parts)

    def comprehension(self, node):
        items=[]

        def walk(depth):
            if depth==len(node.generators):
                items.append(self.expr(node.elt))
                if len(items)>self.size_limit:
                    raise SandboxError16("List size limit")
                return
            generator=node.generators[depth]
            values=self.expr(generator.iter)
            if type(values) not in (tuple,list,range,enumerate):
                raise SandboxError16("Loop must iterate over a finite tuple or list")
            for value in tuple(values):
                self.check()
                self.assign(generator.target,value)
                if all(self.expr(test) for test in generator.ifs):
                    walk(depth+1)

        walk(0)
        return self.bound(items,mutable=True)


class Sandbox17C(Sandbox16):
    allowed=ALLOWED17C
    node_limit=640
    budget_cap_ms=35.

    def validate_node(self, node):
        if isinstance(node,ast.ListComp) and len(node.generators)>2:
            raise SandboxError16("A comprehension may nest at most two loops")
        if isinstance(node,ast.comprehension) and (node.is_async or not isinstance(node.target,(ast.Name,ast.Tuple))
                                                    or not self.valid_target(node.target)):
            raise SandboxError16("Expected a bounded comprehension")
        if isinstance(node,ast.Try) and (node.finalbody or not node.handlers):
            raise SandboxError16("Use try/except without finally")
        if isinstance(node,ast.ExceptHandler):
            kinds=() if node.type is None else node.type.elts if isinstance(node.type,ast.Tuple) else (node.type,)
            if (not all(isinstance(kind,ast.Name) and kind.id in CAUGHT17C for kind in kinds)
                    or node.name is not None and (node.name.startswith("_") or node.name in {"frame","api","mem"})):
                raise SandboxError16("Unsupported exception handler")
        if isinstance(node,ast.Slice) and any(isinstance(part,ast.Slice) for part in (node.lower,node.upper,node.step)):
            raise SandboxError16("Unsupported slice")

    def machine(self, frame, api, memory, budget):
        return Evaluation17C(frame,api,memory,budget)
