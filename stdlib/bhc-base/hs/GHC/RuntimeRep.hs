-- |
-- Module      : GHC.RuntimeRep
-- Description : GHC's runtime-representation types, for GHC.Exts
-- License     : BSD-3-Clause
--
-- 'RuntimeRep', 'VecCount', 'VecElem' and 'Levity' as GHC's @GHC.Types@
-- defines them. An @import GHC.Exts@ brings these in too (the rest of
-- @GHC.Exts@ is builtin), so code that serializes or inspects kinds
-- (binary's @Binary RuntimeRep@) compiles. bhc does not use them itself.
module GHC.RuntimeRep
  ( RuntimeRep (..)
  , VecCount (..)
  , VecElem (..)
  , Levity (..)
  ) where

-- | Whether a boxed type is lifted (has bottom) or unlifted.
data Levity = Lifted | Unlifted
  deriving (Eq, Ord, Show, Enum, Bounded)

-- | The number of elements of a SIMD vector representation.
data VecCount = Vec2 | Vec4 | Vec8 | Vec16 | Vec32 | Vec64
  deriving (Eq, Ord, Show, Enum, Bounded)

-- | The element type of a SIMD vector representation.
data VecElem
  = Int8ElemRep
  | Int16ElemRep
  | Int32ElemRep
  | Int64ElemRep
  | Word8ElemRep
  | Word16ElemRep
  | Word32ElemRep
  | Word64ElemRep
  | FloatElemRep
  | DoubleElemRep
  deriving (Eq, Ord, Show, Enum, Bounded)

-- | The runtime representation of a type's values.
data RuntimeRep
  = VecRep VecCount VecElem
  | TupleRep [RuntimeRep]
  | SumRep [RuntimeRep]
  | BoxedRep Levity
  | IntRep
  | Int8Rep
  | Int16Rep
  | Int32Rep
  | Int64Rep
  | WordRep
  | Word8Rep
  | Word16Rep
  | Word32Rep
  | Word64Rep
  | AddrRep
  | FloatRep
  | DoubleRep
  deriving (Eq, Show)
