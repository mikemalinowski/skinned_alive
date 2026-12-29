**Code Style Guide**

This is intended to give a style guide for the code within this project. 

**Function & Method Docstrings**

```python
def function_name(param1: int, param2: str) -> bool:
    """
    The descriptive part of the function goes here, notice that it starts
    with a carriage return.

    Args:
        param1: The first parameter.
        param2: The second parameter.

    Returns:
        The return value. True for success, False otherwise.

    """
```

Every function and method gets a docstring, including private ones, property getters and setters,
and trivial one-liners.


**Arguments and named arguments**

Generally when calling a function, using named arguments is preferred. 

```python
def foo(bar, car="boo"):
    pass

foo(bar=2, car="banana")
```

This is not a hard rule. Obvious and common calls don't need named arguments, for example
`len(items)`, `print(message)`, `isinstance(item, Bone)` or `range(5)`. Many builtins, numpy
functions and Qt methods are positional-only and will raise if called with keywords, so only
name arguments where the function accepts them.

When there are more than two arguments it is generally preferred to stack them. The count of two
is a guide, not a hard rule: what matters is that a long or hard to read line gets stacked. This
applies to function definitions as well as calls.

```python
def foo(bar, car="boo", color="green"):
    pass

foo(
    bar=2, 
    car="banana", 
    color="yellow",
)
```

**In line comments**

Document what is happening and why its happening throughout a function. Not every line, but
every collection of code that works together. Notice also that we prefer early out logic.

```python
def feed_animal(animal_name):

    # -- start by getting the animal obejct from the name
    animal = resolve_animal(animal_name)

    if not animal:
        return
    
    # -- Find the animals likely food so it always
    # -- uses the right type
    food = likely_food(animal)

    if not animal.likes(food):
        return
    
    # -- To reach here, we're good - so go ahead an feed
    animal.feed()
```


**Complex lines**

Readability is always more important than compact code. This represents the most compreshension in one 
go. 

```python
x = [
    foo
    for foo in bar
    if foo
]
```
And when working with lists or sequences in this way, we stack the logic on per line. This applies
to every comprehension, even a trivial one such as `[x for x in items]`.

This below is absolute example of what not to do: 

```python

  return (
      (x, y, z)
      for x in range(5)
      for y in range(5)
      if x != y
      for z in range(5)
      if y != z
  )
```


**Trailing Comas**

When defining a list of values, the last item should have a trailing coma and the ] should be on the line
after it.
```python

       golomb4 = [
           0,
           1,
           4,
           6,
       ]
```


**Function and class separators**

Its an uncommon pattern, but it helps me read and seperate large blocks of text. 

At the start of a function or class there should be a `# --------` line, where the `---` ends at column 120 (so the line is 120 characters long, indentation included).
For example:

```python

# ----------------------------------------------------------------------------------------------------------------------
class Foo:
    
    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self):
        pass
```

The separator always ends at the same column, so the deeper the indentation the fewer dashes it
has. Methods inside a class therefore get a shorter line than top level functions and classes.

* It goes above any decorators, not between the decorator and the `def`.
* Private methods and property setters get one, like any other method.
* Nested functions (a function defined inside another function) do not get one.

```python

# ----------------------------------------------------------------------------------------------------------------------
class Foo:

    # ------------------------------------------------------------------------------------------------------------------
    @property
    def name(self):
        return self._name

    # ------------------------------------------------------------------------------------------------------------------
    @name.setter
    def name(self, value):

        def _clean(text):
            return text.strip()

        self._name = _clean(value)
```

**Imports**

Imports go in three groups, separated by a blank line: the standard library first, then third
party packages, then relative imports.

```python
import os
import sys

import numpy
import undo

from .core import history
```

**Plugins**
Relative imports are ok, and recommended, for importing files within the folder of that plugin.
The plugin folder, and the plugins folder it is in, need an `__init__.py` for this to work.

Plugins should never relatively import skinned_alive, or anything else outside of their own folder.
They should import skinned_alive by its full name. If they need to inherit from another plugin they
should do from skinned_alive.blah.foo.plugin import whatever

```python
# Do this
import skinned_alive

from . import ui

# Dont do this
from ..... import core
```


