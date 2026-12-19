module Main where
import Data.Bits
import Data.Word
rej :: (Ord a, FiniteBits a, Num a, Monad m) => (g -> m a) -> a -> g -> m a
rej genU range gen = go
  where
    mask = complement zeroBits `shiftR` countLeadingZeros (range .|. 1)
    go = do
      x <- genU gen
      let x' = x .&. mask
      if x' > range then go else pure x'
w64 :: Monad m => g -> m Word64
w64 _ = pure 7
ui :: (Bits a, Integral a, Monad m) => (a, a) -> g -> m a
ui (l, h) gen = do
    let limit = h - l
    b <- case toIntegralSized limit :: Maybe Word64 of
      Just lw -> fromIntegral <$> rej w64 lw gen
      Nothing -> pure 0
    return $ l + b
t :: Monad m => (Integer, Integer) -> m Integer
t p = ui p ()
main :: IO ()
main = t (10, 10 + 2^40) >>= print
