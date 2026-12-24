SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND c.Score=0 AND ph.CreationDate>='2013-04-14 19:51:28'::timestamp AND ph.PostHistoryTypeId=19;
