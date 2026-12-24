SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND ph.CreationDate>='2013-07-12 00:27:53'::timestamp AND ph.PostHistoryTypeId=1;
