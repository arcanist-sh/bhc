{-# LANGUAGE TypeFamilies, FlexibleContexts #-}
module Main where
import Data.Word
import Data.Bits
import Control.Applicative
import Data.List (genericReplicate)
import qualified Data.List.NonEmpty as NE
import Data.Semigroup
type Takes1 g = Word8 -> g
type Takes2 g = Word8 -> Word8 -> g
type family Sink w g
type instance Sink Word8 g = Takes1 g
type instance Sink Word16 g = Takes2 g
class Source w where
  (/-/) :: Sink w g -> w -> g
infixl 6 /-/
instance Source Word8 where
  f /-/ w = f w
instance Source Word16 where
  f /-/ w = f b1 b2
    where b1 = fromIntegral (w `shiftR` 8)
          b2 = fromIntegral w
class Monad m => ML m where
  infixl 5 >>-
  (>>-) :: m a -> (a -> m b) -> m b
  (>>-) = (>>=)
  infixr 4 `thenn`
  thenn :: m a -> m b -> m b
  thenn = (>>)
instance ML Maybe
rep :: (Semigroup a, Integral b) => b -> a -> a
rep b = sconcat . NE.fromList . genericReplicate b
main :: IO ()
main = do
  print ((,,) /-/ (1 :: Word8) /-/ (0x0203 :: Word16) :: (Word8, Word8, Word8))
  print (Just 1 >>- Just . (+ (1 :: Int)))
  print (Just 'a' `thenn` Just 'b')
  print (rep (3 :: Int) "ab", rep (2 :: Integer) [1 :: Int])
  print (getConst (Const "x" :: Const String Int))
