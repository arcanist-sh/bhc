-- |
-- Module      : System.Mem.StableName
-- Description : Names for objects that survive evaluation
-- License     : BSD-3-Clause
--
-- base's 'StableName'.
--
-- = Differences from base
--
-- A stable name is the address of the evaluated object. bhc never moves or
-- frees heap objects, so the address is stable; two names of one object
-- are equal. A value bhc keeps unboxed (a small 'Int') has no object of its
-- own, and its name is derived from the value.
module System.Mem.StableName
  ( StableName
  , makeStableName
  , hashStableName
  , eqStableName
  ) where

import Control.Exception (evaluate)
import Foreign.Ptr (Ptr, ptrToIntPtr)
import Unsafe.Coerce (unsafeCoerce)

-- | The name of an object.
newtype StableName a = StableName (Ptr ())

instance Eq (StableName a) where
  StableName p == StableName q = p == q

-- | The name of the object the value evaluates to.
makeStableName :: a -> IO (StableName a)
makeStableName x = do
  v <- evaluate x
  return (StableName (unsafeCoerce v))

-- | A hash of the name (equal names, equal hashes).
hashStableName :: StableName a -> Int
hashStableName (StableName p) = fromIntegral (ptrToIntPtr p)

-- | Whether two names, perhaps at different types, name one object.
eqStableName :: StableName a -> StableName b -> Bool
eqStableName (StableName p) (StableName q) = p == q
