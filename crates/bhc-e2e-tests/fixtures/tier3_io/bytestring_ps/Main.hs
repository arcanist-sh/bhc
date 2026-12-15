-- bytestring's PS constructor and pattern (pointer, offset, length; random).
import qualified Data.ByteString as B
import Data.ByteString.Internal (ByteString (PS))

len3 :: ByteString -> (Int, Int)
len3 (PS _ off n) = (off, n)

main :: IO ()
main = do
  let bs = B.pack [10, 20, 30, 40]
  print (len3 bs)
  case bs of
    PS fp _ n -> print (B.unpack (PS fp 1 (n - 1)))
