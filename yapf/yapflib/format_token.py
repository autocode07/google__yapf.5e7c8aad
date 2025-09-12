# Copyright 2015 Google Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pytree nodes with extra formatting information.

This is a thin wrapper around a pytree.Leaf node.
"""

import keyword
import re

from lib2to3 import pytree
from lib2to3.pgen2 import token

from yapf.yapflib import pytree_utils
from yapf.yapflib import style

CONTINUATION = token.N_TOKENS
token.N_TOKENS += 1


class Subtype(object):
  """Subtype information about tokens.

  Gleaned from parsing the code. Helps determine the best formatting.
  """
  NONE = 0
  UNARY_OPERATOR = 1
  BINARY_OPERATOR = 2
  SUBSCRIPT_COLON = 3
  DEFAULT_OR_NAMED_ASSIGN = 4
  VARARGS_STAR = 5
  KWARGS_STAR_STAR = 6
  ASSIGN_OPERATOR = 7
  DICTIONARY_KEY = 8
  DICT_SET_GENERATOR = 9
  COMP_FOR = 10
  COMP_IF = 11


class FormatToken(object):
    """A wrapper around pytree Leaf nodes.

  This represents the token plus additional information useful for reformatting
  the code.

  Attributes:
    next_token: The token in the unwrapped line after this token or None if this
      is the last token in the unwrapped line.
    previous_token: The token in the unwrapped line before this token or None if
      this is the first token in the unwrapped line.
    matching_bracket: If a bracket token ('[', '{', or '(') the matching
      bracket.
    whitespace_prefix: The prefix for the whitespace.
    spaces_required_before: The number of spaces required before a token. This
      is a lower-bound for the formatter and not a hard requirement. For
      instance, a comment may have n required spaces before it. But the
      formatter won't place n spaces before all comments. Only those that are
      moved to the end of a line of code. The formatter may use different
      spacing when appropriate.
    can_break_before: True if we're allowed to break before this token.
    must_break_before: True if we're required to break before this token.
    total_length: The total length of the unwrapped line up to and including
      whitespace and this token. However, this doesn't include the initial
      indentation amount.
    split_penalty: The penalty for splitting the line before this token.
  """

    def __init__(self, node):
        """Constructor.

    Arguments:
      node: (pytree.Leaf) The node that's being wrapped.
    """
        self._node = node
        self.next_token = None
        self.previous_token = None
        self.matching_bracket = None
        self.whitespace_prefix = ''
        self.spaces_required_before = 0
        self.can_break_before = False
        self.must_break_before = False
        self.total_length = 0
        self.split_penalty = 0
        self._newlines_before = 0
        self._spaces_before = 0

    def AddWhitespacePrefix(self, newlines_before, spaces=0, indent_level=0):
        """Register a token's whitespace prefix.

    This is the whitespace that will be output before a token's string.

    Arguments:
      newlines_before: (int) The number of newlines to place before the token.
      spaces: (int) The number of spaces to place before the token.
      indent_level: (int) The indentation level.
    """
        self._newlines_before = newlines_before
        self._spaces_before = spaces
        if newlines_before:
            self.whitespace_prefix = '\n' * newlines_before + ' ' * (indent_level + spaces)
        else:
            self.whitespace_prefix = ' ' * spaces

    def AdjustNewlinesBefore(self, newlines_before):
        """Change the number of newlines before this token."""
        self._newlines_before = newlines_before

    def RetainHorizontalSpacing(self):
        if self._node.prefix:
            self.whitespace_prefix = self._node.prefix

    def OpensScope(self):
        return self._node.value in '([{'

    def ClosesScope(self):
        return self._node.value in ')]}'

    def GetPytreeNode(self):
        return self._node

    @property
    def value(self):
        return self._node.value

    @property
    def node(self):
        return self._node

    @property
    def node_split_penalty(self):
        """Split penalty attached to the pytree node of this token.

    Returns:
      The penalty, or None if no annotation is attached.
    """
        return getattr(self._node, 'split_penalty', None)

    @property
    def newlines(self):
        """The number of newlines needed before this token."""
        return self._newlines_before

    @property
    def column(self):
        """The original column number of the node in the source."""
        return self._node.column

    @property
    def lineno(self):
        """The original line number of the node in the source."""
        return self._node.lineno

    @property
    def subtype(self):
        """Extra type information for directing formatting."""
        return getattr(self._node, 'subtype', Subtype.NONE)

    @property
    def is_binary_op(self):
        """Token is a binary operator."""
        return hasattr(self._node, 'subtype') and self._node.subtype == Subtype.BINARY_OPERATOR

    @property
    def name(self):
        """A string representation of the node's name."""
        return token.tok_name.get(self._node.type, str(self._node.type))

    def __repr__(self):
        return 'FormatToken(type={}, value={!r})'.format(self.name, self.value)

    @property
    def is_comment(self):
        return self._node.type == token.COMMENT

    @property
    def is_continuation(self):
        return self._node.type == CONTINUATION

    @property
    def is_keyword(self):
        return self._node.type == token.NAME and keyword.iskeyword(self._node.value)

    @property
    def is_name(self):
        return self._node.type == token.NAME

    @property
    def is_number(self):
        return self._node.type == token.NUMBER

    @property
    def is_string(self):
        return self._node.type == token.STRING

    @property
    def is_multiline_string(self):
        if not self.is_string:
            return False
        return '\n' in self._node.value

    @property
    def is_docstring(self):
        if not self.is_string:
            return False
        # A docstring is typically the first statement in a module, function, class, or method
        # This is a simplified check - in practice, this would need more context
        parent = self._node.parent
        if parent and parent.type in (pytree_utils.NodeName('simple_stmt'), 
                                     pytree_utils.NodeName('expr_stmt')):
            return True
        return False
