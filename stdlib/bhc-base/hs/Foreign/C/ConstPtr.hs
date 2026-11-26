-- |
-- Module      : Foreign.C.ConstPtr
-- Description : Pointers to const-qualified C data
-- License     : BSD-3-Clause
--
-- Part of BHC's base library: 'ConstPtr' marks a pointer a C prototype
-- declares @const@. It is the pointer itself (spec/BHC-BRIEF-0007).
module Foreign.C.ConstPtr
  ( ConstPtr (..)
  ) where

import Foreign.Ptr (Ptr)

-- | A pointer to const-qualified data, for foreign imports whose C
-- prototype says @const T *@.
newtype ConstPtr a = ConstPtr { unConstPtr :: Ptr a }
