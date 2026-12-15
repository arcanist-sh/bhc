{-# LANGUAGE CApiFFI #-}
-- `foreign import capi`: a static inline function, a function-like macro,
-- a `value` constant and a void function, each through a generated C
-- wrapper that includes the header (hashable's xxHash imports).
module Main where

import Data.Int (Int64)
import Data.Word (Word32, Word64)
import Foreign.Marshal.Alloc (alloca)
import Foreign.Ptr (Ptr)
import Foreign.Storable (peek)

foreign import capi unsafe "capi_fixture.h fixture_mix"
  fixtureMix :: Word64 -> Word32 -> Word64

foreign import capi unsafe "capi_fixture.h FIXTURE_TWICE"
  fixtureTwice :: Int -> Int

foreign import capi unsafe "capi_fixture.h value FIXTURE_ANSWER"
  fixtureAnswer :: Int

foreign import capi unsafe "capi_fixture.h fixture_store"
  fixtureStore :: Ptr Int64 -> Int64 -> IO ()

main :: IO ()
main = do
  print (fixtureMix 10 7)
  print (fixtureTwice 21)
  print fixtureAnswer
  v <- alloca $ \p -> fixtureStore p 99 >> peek p
  print v
