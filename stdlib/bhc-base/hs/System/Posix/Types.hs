{-# LANGUAGE GeneralizedNewtypeDeriving #-}
-- |
-- Module      : System.Posix.Types
-- Description : The POSIX types
-- License     : BSD-3-Clause
--
-- base's @System.Posix.Types@: each POSIX type is a newtype over the Haskell
-- type of its size, with the numeric classes of that type and a @Show@ that
-- shows the number, as in "Foreign.C.Types". The sizes are macOS's, where
-- GHC's base has those; a program that passes one to C on another system by
-- address would see the difference (@CMode@ and @CNlink@ are 32 and 64 bits
-- on Linux).
module System.Posix.Types
  ( -- * The C types
    CBlkCnt (..)
  , CBlkSize (..)
  , CCc (..)
  , CClockId (..)
  , CDev (..)
  , CFsBlkCnt (..)
  , CFsFilCnt (..)
  , CGid (..)
  , CId (..)
  , CIno (..)
  , CKey (..)
  , CMode (..)
  , CNfds (..)
  , CNlink (..)
  , COff (..)
  , CPid (..)
  , CRLim (..)
  , CSocklen (..)
  , CSpeed (..)
  , CSsize (..)
  , CTcflag (..)
  , CUid (..)
  , Fd (..)
    -- * Their Haskell names
  , ByteCount
  , ClockTick
  , DeviceID
  , EpochTime
  , FileID
  , FileMode
  , FileOffset
  , GroupID
  , Limit
  , LinkCount
  , ProcessGroupID
  , ProcessID
  , UserID
  ) where

import Data.Bits (Bits (..), FiniteBits (..))
import Data.Int (Int32, Int64)
import Data.Word (Word16, Word32, Word64, Word8)
import Foreign.C.Types (CClock, CInt (..), CLong, CSize, CTime)

-- | POSIX's type of that name, as a 'Int64'.
newtype CBlkCnt = CBlkCnt Int64
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CBlkCnt where
  showsPrec d (CBlkCnt x) = showsPrec d x

-- | POSIX's type of that name, as a 'Int32'.
newtype CBlkSize = CBlkSize Int32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CBlkSize where
  showsPrec d (CBlkSize x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word8'.
newtype CCc = CCc Word8
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CCc where
  showsPrec d (CCc x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word32'.
newtype CClockId = CClockId Word32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CClockId where
  showsPrec d (CClockId x) = showsPrec d x

-- | POSIX's type of that name, as a 'Int32'.
newtype CDev = CDev Int32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CDev where
  showsPrec d (CDev x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word32'.
newtype CFsBlkCnt = CFsBlkCnt Word32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CFsBlkCnt where
  showsPrec d (CFsBlkCnt x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word32'.
newtype CFsFilCnt = CFsFilCnt Word32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CFsFilCnt where
  showsPrec d (CFsFilCnt x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word32'.
newtype CGid = CGid Word32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CGid where
  showsPrec d (CGid x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word32'.
newtype CId = CId Word32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CId where
  showsPrec d (CId x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word64'.
newtype CIno = CIno Word64
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CIno where
  showsPrec d (CIno x) = showsPrec d x

-- | POSIX's type of that name, as a 'Int32'.
newtype CKey = CKey Int32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CKey where
  showsPrec d (CKey x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word16'.
newtype CMode = CMode Word16
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CMode where
  showsPrec d (CMode x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word32'.
newtype CNfds = CNfds Word32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CNfds where
  showsPrec d (CNfds x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word16'.
newtype CNlink = CNlink Word16
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CNlink where
  showsPrec d (CNlink x) = showsPrec d x

-- | POSIX's type of that name, as a 'Int64'.
newtype COff = COff Int64
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show COff where
  showsPrec d (COff x) = showsPrec d x

-- | POSIX's type of that name, as a 'Int32'.
newtype CPid = CPid Int32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CPid where
  showsPrec d (CPid x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word64'.
newtype CRLim = CRLim Word64
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CRLim where
  showsPrec d (CRLim x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word32'.
newtype CSocklen = CSocklen Word32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CSocklen where
  showsPrec d (CSocklen x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word64'.
newtype CSpeed = CSpeed Word64
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CSpeed where
  showsPrec d (CSpeed x) = showsPrec d x

-- | POSIX's type of that name, as a 'Int64'.
newtype CSsize = CSsize Int64
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CSsize where
  showsPrec d (CSsize x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word64'.
newtype CTcflag = CTcflag Word64
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CTcflag where
  showsPrec d (CTcflag x) = showsPrec d x

-- | POSIX's type of that name, as a 'Word32'.
newtype CUid = CUid Word32
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show CUid where
  showsPrec d (CUid x) = showsPrec d x

-- | A file descriptor.
newtype Fd = Fd CInt
  deriving (Eq, Ord, Num, Enum, Real, Integral, Bits, FiniteBits)

instance Show Fd where
  showsPrec d (Fd x) = showsPrec d x

type ByteCount = CSize
type ClockTick = CClock
type DeviceID = CDev
type EpochTime = CTime
type FileID = CIno
type FileMode = CMode
type FileOffset = COff
type GroupID = CGid
type Limit = CLong
type LinkCount = CNlink
type ProcessGroupID = CPid
type ProcessID = CPid
type UserID = CUid
