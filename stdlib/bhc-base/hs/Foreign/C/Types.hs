{-# LANGUAGE GeneralizedNewtypeDeriving #-}
-- |
-- Module      : Foreign.C.Types
-- Description : The C types
-- License     : BSD-3-Clause
--
-- base's @Foreign.C.Types@: each C type is a newtype over the Haskell type of
-- its size on a 64-bit target (LP64: @long@ is 64 bits), with the numeric
-- classes of that type and a @Show@ that shows the number, as in base.
-- Codegen marshals them by name across the FFI, and a newtype is the value
-- itself at run time.
module Foreign.C.Types
  ( CChar (..)
  , CSChar (..)
  , CUChar (..)
  , CShort (..)
  , CUShort (..)
  , CInt (..)
  , CUInt (..)
  , CLong (..)
  , CULong (..)
  , CLLong (..)
  , CULLong (..)
  , CPtrdiff (..)
  , CSize (..)
  , CWchar (..)
  , CSigAtomic (..)
  , CIntPtr (..)
  , CUIntPtr (..)
  , CIntMax (..)
  , CUIntMax (..)
  , CBool (..)
  , CClock (..)
  , CTime (..)
  , CUSeconds (..)
  , CSUSeconds (..)
  , CFloat (..)
  , CDouble (..)
  ) where

import Data.Int (Int16, Int32, Int64, Int8)
import Data.Word (Word16, Word32, Word64, Word8)

-- | C's type of that name, as a 'Int8'.
newtype CChar = CChar Int8
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CChar where
  showsPrec d (CChar x) = showsPrec d x

instance Bounded CChar where
  minBound = CChar (-128)
  maxBound = CChar 127

-- | C's type of that name, as a 'Int8'.
newtype CSChar = CSChar Int8
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CSChar where
  showsPrec d (CSChar x) = showsPrec d x

instance Bounded CSChar where
  minBound = CSChar (-128)
  maxBound = CSChar 127

-- | C's type of that name, as a 'Word8'.
newtype CUChar = CUChar Word8
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CUChar where
  showsPrec d (CUChar x) = showsPrec d x

instance Bounded CUChar where
  minBound = CUChar (0)
  maxBound = CUChar 255

-- | C's type of that name, as a 'Int16'.
newtype CShort = CShort Int16
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CShort where
  showsPrec d (CShort x) = showsPrec d x

instance Bounded CShort where
  minBound = CShort (-32768)
  maxBound = CShort 32767

-- | C's type of that name, as a 'Word16'.
newtype CUShort = CUShort Word16
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CUShort where
  showsPrec d (CUShort x) = showsPrec d x

instance Bounded CUShort where
  minBound = CUShort (0)
  maxBound = CUShort 65535

-- | C's type of that name, as a 'Int32'.
newtype CInt = CInt Int32
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CInt where
  showsPrec d (CInt x) = showsPrec d x

instance Bounded CInt where
  minBound = CInt (-2147483648)
  maxBound = CInt 2147483647

-- | C's type of that name, as a 'Word32'.
newtype CUInt = CUInt Word32
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CUInt where
  showsPrec d (CUInt x) = showsPrec d x

instance Bounded CUInt where
  minBound = CUInt (0)
  maxBound = CUInt 4294967295

-- | C's type of that name, as a 'Int64'.
newtype CLong = CLong Int64
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CLong where
  showsPrec d (CLong x) = showsPrec d x

instance Bounded CLong where
  minBound = CLong (-9223372036854775808)
  maxBound = CLong 9223372036854775807

-- | C's type of that name, as a 'Word64'.
newtype CULong = CULong Word64
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CULong where
  showsPrec d (CULong x) = showsPrec d x

instance Bounded CULong where
  minBound = CULong (0)
  maxBound = CULong 18446744073709551615

-- | C's type of that name, as a 'Int64'.
newtype CLLong = CLLong Int64
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CLLong where
  showsPrec d (CLLong x) = showsPrec d x

instance Bounded CLLong where
  minBound = CLLong (-9223372036854775808)
  maxBound = CLLong 9223372036854775807

-- | C's type of that name, as a 'Word64'.
newtype CULLong = CULLong Word64
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CULLong where
  showsPrec d (CULLong x) = showsPrec d x

instance Bounded CULLong where
  minBound = CULLong (0)
  maxBound = CULLong 18446744073709551615

-- | C's type of that name, as a 'Int64'.
newtype CPtrdiff = CPtrdiff Int64
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CPtrdiff where
  showsPrec d (CPtrdiff x) = showsPrec d x

instance Bounded CPtrdiff where
  minBound = CPtrdiff (-9223372036854775808)
  maxBound = CPtrdiff 9223372036854775807

-- | C's type of that name, as a 'Word64'.
newtype CSize = CSize Word64
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CSize where
  showsPrec d (CSize x) = showsPrec d x

instance Bounded CSize where
  minBound = CSize (0)
  maxBound = CSize 18446744073709551615

-- | C's type of that name, as a 'Int32'.
newtype CWchar = CWchar Int32
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CWchar where
  showsPrec d (CWchar x) = showsPrec d x

instance Bounded CWchar where
  minBound = CWchar (-2147483648)
  maxBound = CWchar 2147483647

-- | C's type of that name, as a 'Int32'.
newtype CSigAtomic = CSigAtomic Int32
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CSigAtomic where
  showsPrec d (CSigAtomic x) = showsPrec d x

instance Bounded CSigAtomic where
  minBound = CSigAtomic (-2147483648)
  maxBound = CSigAtomic 2147483647

-- | C's type of that name, as a 'Int64'.
newtype CIntPtr = CIntPtr Int64
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CIntPtr where
  showsPrec d (CIntPtr x) = showsPrec d x

instance Bounded CIntPtr where
  minBound = CIntPtr (-9223372036854775808)
  maxBound = CIntPtr 9223372036854775807

-- | C's type of that name, as a 'Word64'.
newtype CUIntPtr = CUIntPtr Word64
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CUIntPtr where
  showsPrec d (CUIntPtr x) = showsPrec d x

instance Bounded CUIntPtr where
  minBound = CUIntPtr (0)
  maxBound = CUIntPtr 18446744073709551615

-- | C's type of that name, as a 'Int64'.
newtype CIntMax = CIntMax Int64
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CIntMax where
  showsPrec d (CIntMax x) = showsPrec d x

instance Bounded CIntMax where
  minBound = CIntMax (-9223372036854775808)
  maxBound = CIntMax 9223372036854775807

-- | C's type of that name, as a 'Word64'.
newtype CUIntMax = CUIntMax Word64
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CUIntMax where
  showsPrec d (CUIntMax x) = showsPrec d x

instance Bounded CUIntMax where
  minBound = CUIntMax (0)
  maxBound = CUIntMax 18446744073709551615

-- | C's type of that name, as a 'Word8'.
newtype CBool = CBool Word8
  deriving (Eq, Ord, Num, Enum, Real, Integral)

instance Show CBool where
  showsPrec d (CBool x) = showsPrec d x

instance Bounded CBool where
  minBound = CBool (0)
  maxBound = CBool 255

-- | C's type of that name, as a 'Int64'.
newtype CClock = CClock Int64
  deriving (Eq, Ord, Num, Enum, Real)

instance Show CClock where
  showsPrec d (CClock x) = showsPrec d x

-- | C's type of that name, as a 'Int64'.
newtype CTime = CTime Int64
  deriving (Eq, Ord, Num, Enum, Real)

instance Show CTime where
  showsPrec d (CTime x) = showsPrec d x

-- | C's type of that name, as a 'Word32'.
newtype CUSeconds = CUSeconds Word32
  deriving (Eq, Ord, Num, Enum, Real)

instance Show CUSeconds where
  showsPrec d (CUSeconds x) = showsPrec d x

-- | C's type of that name, as a 'Int64'.
newtype CSUSeconds = CSUSeconds Int64
  deriving (Eq, Ord, Num, Enum, Real)

instance Show CSUSeconds where
  showsPrec d (CSUSeconds x) = showsPrec d x

-- | C's type of that name, as a 'Float'.
newtype CFloat = CFloat Float
  deriving (Eq, Ord, Num, Fractional, Floating, Real, RealFrac, RealFloat)

instance Show CFloat where
  showsPrec d (CFloat x) = showsPrec d x

-- | C's type of that name, as a 'Double'.
newtype CDouble = CDouble Double
  deriving (Eq, Ord, Num, Fractional, Floating, Real, RealFrac, RealFloat)

instance Show CDouble where
  showsPrec d (CDouble x) = showsPrec d x
