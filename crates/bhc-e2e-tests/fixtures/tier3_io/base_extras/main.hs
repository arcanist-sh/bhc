-- Const through Control.Applicative, the clocks, and operator methods
-- defined as (*) and infix -. (Data.Complex's values are wrong at run time
-- until #186; it is only compiled here.)
import Control.Applicative (Const (..))
import Data.Complex
import Data.Time.Clock.POSIX (getPOSIXTime)
import System.CPUTime (cpuTimePrecision, getCPUTime)

newtype Meters = Meters Double

instance Show Meters where
  show (Meters m) = show m ++ "m"

instance Num Meters where
  Meters a + Meters b = Meters (a + b)
  (*) (Meters a) (Meters b) = Meters (a * b)
  abs (Meters a) = Meters (abs a)
  signum (Meters a) = Meters (signum a)
  fromInteger n = Meters (fromInteger n)
  negate (Meters a) = Meters (negate a)
  Meters a - Meters b = Meters (a - b)

main :: IO ()
main = do
  let c = Const "kept" :: Const String Int
  print (getConst (fmap (+ 1) c))
  print (getConst (Const [1, 2] <*> Const [3 :: Int] :: Const [Int] ()))
  let _z = 3 :+ (-4) :: Complex Double
  print (Meters 2 * Meters 3 + 1)
  print (Meters 10 - Meters 4)
  t <- getPOSIXTime
  print (t > 1.7e9)
  cpu <- getCPUTime
  print (cpu >= 0, cpuTimePrecision > 0)
